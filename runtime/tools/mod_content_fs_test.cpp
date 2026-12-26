// Exercise the actual HLE filesystem with synthetic files and a small guest-memory window.
#include "runtime.h"
#include "savestate.h"
#include "mods/content.h"
#include <array>
#include <atomic>
#include <thread>
#include <barrier>
#ifdef __linux__
#include <csignal>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif
#include <cassert>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/mman.h>
#endif
namespace fs=std::filesystem;
namespace {std::map<std::string,PpcFunc>& functions(){static std::map<std::string,PpcFunc> f;return f;}constexpr uint32_t base=0x10000000;}
HleReg::HleReg(const char* lib,const char* name,PpcFunc fn){functions()[std::string(lib)+":"+name]=fn;}
bool g_trace_hle=false;
void log_msg(const char*,...){}
namespace config {std::string game_dir,save_dir;}
namespace mem {
std::string read_cstr(uint32_t ea){return reinterpret_cast<const char*>(ptr(ea));}
void write_cstr(uint32_t ea,const std::string& s,uint32_t max){if(max){auto n=std::min<size_t>(max-1,s.size());memcpy(ptr(ea),s.data(),n);ptr(ea)[n]=0;}}
}
namespace threads {void block_begin(){}void block_end(){}}
namespace wwatch {void host_write_begin(uint32_t,uint32_t){}void host_write_end(uint32_t,uint32_t){}}
[[noreturn]] void fatal(const char*,...){std::abort();}
static std::atomic<int> calls[3];
static std::barrier pause_at_callback(2);
uint32_t guest_call(Cpu*,uint32_t fn,std::initializer_list<uint32_t>){
    ++calls[fn];
    if(fn==2) {
        pause_at_callback.arrive_and_wait();
        pause_at_callback.arrive_and_wait();
    }
    return 0;
}
bool os_send_message(uint32_t,const std::array<uint32_t,4>&,uint32_t){return true;}
void fs_ss_save(ss::Writer&);void fs_ss_load(ss::Reader&);
int32_t call(const char* name,std::initializer_list<uint32_t> args){
 Cpu c{};
 c.r[1]=base+0xE000;
 size_t i=0;
 for(auto a:args){
  if(i<8)c.r[3+i]=a;
  else st32(c.r[1]+8+4*(i-8),a);
  ++i;
 }
 functions().at(name)(&c);
 return int32_t(c.r[3]);
}
uint32_t open(const std::string& path,const std::string& mode="rb"){
 mem::write_cstr(base,path,1024);mem::write_cstr(base+1024,mode,32);
 assert(call("coreinit:FSOpenFile",{0,0,base,base+1024,base+1100,0})==0);return ld32(base+1100);
}
std::string read(uint32_t handle,uint32_t count){auto n=call("coreinit:FSReadFile",{0,0,base+8192,1,count,handle,0});assert(n>=0);return {reinterpret_cast<char*>(mem::ptr(base+8192)),size_t(n)};}
void close(uint32_t handle){assert(call("coreinit:FSCloseFile",{0,0,handle})==0);}
std::string text(const fs::path& p){std::ifstream in(p);return {std::istreambuf_iterator<char>(in),{}};}
bool fs_save_busy();
static void check_queue() {
    constexpr uint32_t q=base+0x6000, t=base+0x6100, buf=base+0x6200, info=base+0x6300;
    auto setup=[&](bool pause){
        calls[1]=calls[2]=0;
        call("coreinit:MPInitTaskQ",{q,buf,4});
        for(unsigned i=0;i<2;i++){
            call("coreinit:MPInitTask",{t+i*64, pause && i==0 ? 2u : 1u,0,0});
            assert(call("coreinit:MPEnqueTask",{q,t+i*64})==1);
        }
        assert(call("coreinit:MPStartTaskQ",{q})==1);
    };
    auto resume=[&]{
        assert(call("coreinit:MPStartTaskQ",{q})==1);
        assert(call("coreinit:MPRunTasksFromTaskQ",{q,1})==1);
        assert(call("coreinit:MPGetTaskQInfo",{q,info})==1);
        assert(ld32(info)==16 && ld32(info+4)==2 && !ld32(info+8) && !ld32(info+12) && ld32(info+16)==2);
        assert(call("coreinit:MPRunTasksFromTaskQ",{q,1})==0);
    };
    setup(false);
    assert(call("coreinit:MPDequeTask",{q})==int32_t(t));
    assert(call("coreinit:MPStopTaskQ",{q})==1);
    assert(call("coreinit:MPRunTask",{t})==0);
    resume();
    assert(calls[1]==2);
    setup(true);
    std::thread worker([&]{assert(call("coreinit:MPRunTasksFromTaskQ",{q,1})==1);});
    pause_at_callback.arrive_and_wait();
    assert(call("coreinit:MPStopTaskQ",{q})==1);
    assert(call("coreinit:MPGetTaskQInfo",{q,info})==1);
    assert(ld32(info)==4 && ld32(info+12)==1);
    pause_at_callback.arrive_and_wait();
    worker.join();
    resume();
    assert(calls[1]==1 && calls[2]==1);
}

static void check_save(const fs::path& root) {
    const auto path=root/"save/user/fixture.bin";
    const std::string old(24576,'S'), next(old.size(),'N');
    std::ofstream(path,std::ios::binary)<<old;
    auto start=[]{
        mem::write_cstr(base,"fixture.bin",128);
        mem::write_cstr(base+1024,"w",8);
        assert(call("nn_save:SAVEOpenFile",{0,0,1,base,base+1024,base+1100,0})==0);
        assert(fs_save_busy());
        return ld32(base+1100);
    };
    auto put=[](uint32_t h){
        return call("coreinit:FSWriteFileWithPos",{0,0,base+8192,1,24576,0,h,0,0});
    };
    memcpy(mem::ptr(base+8192),next.data(),next.size());
    auto h=start();
    assert(text(path)==old);
    assert(call("coreinit:FSCloseFile",{0,0,h})<0 && text(path)==old);
    h=start();
    assert(put(h)==24576 && text(path)==old);
    assert(call("nn_save:SAVERollbackQuota",{0,0,1,0})==0);
    assert(call("coreinit:FSCloseFile",{0,0,h})<0 && text(path)==old);
#ifdef __linux__
    for(unsigned limit : {0u,4096u}) {
        h=start();
        rlimit prev{};
        assert(getrlimit(RLIMIT_FSIZE,&prev)==0);
        rlimit capped{limit,prev.rlim_max};
        auto handler=std::signal(SIGXFSZ,SIG_IGN);
        assert(setrlimit(RLIMIT_FSIZE,&capped)==0);
        assert(put(h)<0);
        assert(call("coreinit:FSCloseFile",{0,0,h})<0);
        assert(setrlimit(RLIMIT_FSIZE,&prev)==0);
        std::signal(SIGXFSZ,handler);
        assert(text(path)==old && !fs_save_busy());
    }
    auto child=fork();
    assert(child>=0);
    if(!child) _exit(put(start())==24576 ? 0 : 1);
    int result=0;
    assert(waitpid(child,&result,0)==child && WIFEXITED(result) && WEXITSTATUS(result)==0);
    assert(text(path)==old);
#endif
    h=start();
    assert(put(h)==24576);
    assert(call("nn_save:SAVEFlushQuota",{0,0,1,0})==0);
    close(h);
    assert(!fs_save_busy() && text(path)==next);
    h=open("/vol/save/user/fixture.bin");
    assert(read(h,24576)==next);
    close(h);
    constexpr uint32_t client=base+0x5000;
    call("coreinit:FSAddClient",{client,0});
    auto cwd=[](const char* value) {
        mem::write_cstr(base,value,512);
        assert(call("coreinit:FSChangeDir",{client,0,base,0})==0);
    };
    cwd("/vol/content/res");
    ss::Writer w;
    fs_ss_save(w);
    cwd("/vol/content");
    ss::Reader r(w.b.data(),w.b.size());
    fs_ss_load(r);
    assert(r.ok && r.at_end());
    assert(call("coreinit:FSGetCwd",{client,0,base,512,0})==0);
    assert(mem::read_cstr(base)=="/vol/content/res");
    ss::Reader legacy(w.b.data(),12); // next handle and two empty handle sets
    fs_ss_load(legacy);
    assert(legacy.ok && legacy.at_end());
    assert(call("coreinit:FSGetCwd",{client,0,base,512,0})==0);
    assert(mem::read_cstr(base)=="/vol/content");
    for(int i=0;i<32;++i) {
        h=open("/vol/save/user/fixture.bin");
        std::thread query([h]{
            int rc=call("coreinit:FSGetStatFile",{0,0,h,base+2048,0});
            assert(rc==0 || rc==-6);
        });
        close(h);
        query.join();
    }
}
int main(int argc,char** argv){
 assert(argc==2);bool on=std::string(argv[1])=="on";assert(on||std::string(argv[1])=="off");
 auto address=mem::ptr(base);constexpr size_t memory_size=65536;
#ifdef _WIN32
 auto memory=VirtualAlloc(address,memory_size,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE);
#else
 auto memory=mmap(address,memory_size,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
#endif
 assert(memory==address);
 auto root=fs::temp_directory_path()/("wwhd-fs-content-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
 config::game_dir=(root/"game").string();config::save_dir=(root/"save").string();
 auto original=root/"game"/"content"/"res"/"Object"/"model.arc",replacement=root/"mod"/"res"/"Object"/"model.arc";
 fs::create_directories(original.parent_path());fs::create_directories(replacement.parent_path());fs::create_directories(root/"game"/"code");fs::create_directories(root/"game"/"meta");fs::create_directories(root/"save"/"user");
 std::ofstream(original)<<"original";std::ofstream(replacement)<<"replacement bytes";
 std::ofstream(original.parent_path()/"other.arc")<<"fallback";std::ofstream(root/"game"/"code"/"model.arc")<<"code";std::ofstream(root/"game"/"meta"/"model.arc")<<"meta";std::ofstream(root/"save"/"user"/"model.arc")<<"save";
 if(on)mods::content::activate(mods::content::index(root/"mod"));
 auto expected=on?"replacement bytes":"original";
 auto h=open("/vol/content/RES/object/MODEL.arc");assert(read(h,64)==expected);close(h);
 h=open("res/Object/model.arc");assert(read(h,64)==expected);close(h);
 h=open("/vol/content/res/Object/other.arc");assert(read(h,64)=="fallback");close(h);
 for(auto volume:{"code","meta"}){h=open(std::string("/vol/")+volume+"/model.arc");assert(read(h,64)==volume);close(h);}
 h=open("/vol/save/user/model.arc");assert(read(h,64)=="save");close(h);
 // Path and handle stat sizes must both report the file actually read.
 mem::write_cstr(base,"/vol/content/res/Object/model.arc",1024);assert(call("coreinit:FSGetStat",{0,0,base,base+2048,0})==0);assert(ld32(base+2048+0x10)==strlen(expected));
 h=open("/vol/content/res/Object/model.arc");assert(call("coreinit:FSGetStatFile",{0,0,h,base+2048,0})==0);assert(ld32(base+2048+0x10)==strlen(expected));
 assert(read(h,3)==std::string(expected).substr(0,3));ss::Writer snapshot;fs_ss_save(snapshot);
 assert(read(h,64)==std::string(expected).substr(3));ss::Reader reader(snapshot.b.data(),snapshot.b.size());fs_ss_load(reader);assert(reader.ok&&reader.at_end());assert(read(h,64)==std::string(expected).substr(3));close(h);
 // Update/write opens bypass replacement files, including savestate reopens.
 h=open("/vol/content/res/Object/model.arc","r+b");assert(read(h,3)=="ori");ss::Writer update;fs_ss_save(update);ss::Reader resume(update.b.data(),update.b.size());fs_ss_load(resume);assert(read(h,64)=="ginal");close(h);
 h=open("/vol/save/user/model.arc","wb");memcpy(mem::ptr(base+8192),"safe",4);assert(call("coreinit:FSWriteFile",{0,0,base+8192,1,4,h,0})==4);close(h);assert(text(root/"save"/"user"/"model.arc")=="safe");
 // A positioned write returns whole elements and leaves the cursor after its data.
 h=open("/vol/save/user/model.arc","r+b");
 memcpy(mem::ptr(base+8192),"XY",2);
 assert(call("coreinit:FSWriteFileWithPos",{0,0,base+8192,2,1,1,h,0})==1);
 assert(call("coreinit:FSWriteFile",{0,0,base+8192,1,1,h,0})==1);
 close(h);
 h=open("/vol/save/user/model.arc");
 assert(read(h,64)=="sXYX");
 close(h);
 h=open("/vol/save/user/model.arc","r+b");
 constexpr uint32_t block=base+0xA000, params=base+0xC000;
 memcpy(mem::ptr(base+8192),"XY",2);
 assert(call("coreinit:FSWriteFileWithPosAsync",{0,block,base+8192,2,1,0,h,0,0,params})==0);
 assert(ld32(block+0xA40+0x24)==1);
 close(h);
 assert(call("coreinit:FSWriteFileWithPos",{0,0,base+8192,2,1,0,h,0})<0);
 assert(text(root/"save"/"user"/"model.arc")=="XYYX");
 // Directory enumeration retains original names but must describe replacement sizes.
 mem::write_cstr(base,"/vol/content/res/Object",1024);assert(call("coreinit:FSOpenDir",{0,0,base,base+1100,0})==0);auto dir=ld32(base+1100);bool found=false;
 while(call("coreinit:FSReadDir",{0,0,dir,base+2048,0})==0){if(mem::read_cstr(base+2048+0x64)=="model.arc"){found=true;assert(ld32(base+2048+0x10)==strlen(expected));}}
 assert(found);assert(call("coreinit:FSCloseDir",{0,0,dir})==0);
 check_save(root);
 check_queue();
 std::cout<<"atomic save, cwd, concurrent stat and MP restart passed\n";
 assert(text(original)=="original"&&text(replacement)=="replacement bytes");fs::remove_all(root);
#ifdef _WIN32
 VirtualFree(memory,0,MEM_RELEASE);
#else
 munmap(memory,memory_size);
#endif
 std::cout<<"Guest FS "<<(on?"enabled":"disabled")<<": open/read/stat/enumerate/write/savestate passed\n";
}
