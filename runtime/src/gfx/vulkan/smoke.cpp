// No game assets: assertions inspect data returned by the actual Vulkan device.
#include "backend.h"
#include "buffer_cache.h"
#include "render_prof.h"
#include "write_watch.h"
#include "shaders.h"
#include "gx2/gx2.h"
#include "gx2/gx2_regs.h"
#include "Cafe/HW/Latte/ISA/LatteReg.h"
#include "gx2/gx2_cmd.h"
#include "gx2_texture_regs.h"
#include "Cafe/HW/Latte/ISA/RegDefines.h"
#include "Cafe/HW/Latte/Core/FetchShader.h"
#include "runtime.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <zlib.h>
#include <stdexcept>
#include <string>

extern "C" void imp_gx2_GX2RCreateSurfaceUserMemory(Cpu*);
extern "C" void imp_gx2_GX2SetColorBuffer(Cpu*);
extern "C" void imp_gx2_GX2CopyColorBufferToScanBuffer(Cpu*);

namespace gx2 { bool swap_backpressure_test(); }
namespace gfxvk {
extern uint64_t g_stat_full_checks, g_stat_uploads;
void request_tv_dump(const std::string&,int);
namespace {
void require(bool condition,const char* message) { if(!condition)throw std::runtime_error(message); }
void user_surface_check() {
 const uint32_t desc = mem::host_alloc(sizeof(GX2Surface), 4);
 auto& surface = *reinterpret_cast<GX2Surface*>(mem::ptr(desc));
 surface = {};
 surface.dim = Latte::E_DIM::DIM_2D;
 surface.format = Latte::E_GX2SURFFMT::R8_G8_B8_A8_UNORM;
 surface.width = surface.height = 16;
 surface.depth = 1;
 surface.numLevels = 2;
 const uint32_t image = mem::host_alloc(65536, 2048), mip = mem::host_alloc(4096, 2048);
 Cpu cpu{};
 cpu.r[3] = desc; cpu.r[4] = image; cpu.r[5] = mip; cpu.r[6] = 0x60003801;
 imp_gx2_GX2RCreateSurfaceUserMemory(&cpu);
 require(cpu.r[3] == 1 && surface.resFlag == 0x3801 && surface.imagePtr == image &&
         surface.mipPtr == mip && surface.imageSize && surface.mipSize && surface.pitch,
         "GX2R user surface did not retain guest backing or calculate its layout");
}
void compact_fetch_layout_check() {
 // Identical shader code and stride can use different byte offsets in interleaved vertices.
 std::vector<uint32_t> regs(mmSQ_PGM_START_FS + 2);
 auto layout = [&](uint32_t offset) {
  const uint32_t program = mem::host_alloc(32, 256);
  const uint32_t words[] = {0x57574653,1,0,0,0,offset,0x13,0x00010203};
  for (unsigned i=0;i<std::size(words);++i) st32(program+4*i,words[i]);
  regs[mmSQ_PGM_START_FS] = program >> 8;
  auto* fs = vk::get_fetch_shader(regs.data(), nullptr);
  require(fs != nullptr, "compact fetch layout missing");
  return fs->vkPipelineHashFragment;
 };
 const auto original = layout(0);
 require(original != layout(16) && original == layout(0), "compact fetch layout cache alias");
}
struct Image {
 Surface s;
 Image(uint32_t w,uint32_t h,uint32_t format,bool depth=false,uint32_t layers=1,uint32_t mips=1) {
  s.width=w;s.height=h;s.pitch=w;s.format=format;s.isDepth=depth;s.slices=layers;s.mips=mips;s.dim=layers>1?5:1;s.fmt=format_info(format,depth);create_surface_image(&s,true);
 }
 ~Image(){destroy_surface_image(&s);}
};
std::vector<uint8_t> read_image(Surface& s,VkImageAspectFlags aspect,uint32_t bytes,uint32_t mip=0,uint32_t layer=0,uint32_t z=0) {
 uint32_t w=std::max(1u,s.extent.width>>mip),h=std::max(1u,s.extent.height>>mip);
 Buffer b=create_readback_buffer(size_t(w)*h*bytes);
 transition_image(&s,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT);
 VkBufferImageCopy copy{};copy.imageSubresource={aspect,mip,layer,1};copy.imageOffset.z=int32_t(z);copy.imageExtent={w,h,1};
 auto cmd=command_buffer();vkCmdCopyImageToBuffer(cmd,s.image,s.layout,b.buffer,1,&copy);
 VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;barrier.srcQueueFamilyIndex=barrier.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;barrier.buffer=b.buffer;barrier.size=VK_WHOLE_SIZE;
 vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,0,nullptr,1,&barrier,0,nullptr);
 try {flush();std::vector<uint8_t> result(size_t(w)*h*bytes);memcpy(result.data(),b.mapped,result.size());defer_buffer(b);return result;}
 catch(...){defer_buffer(b);throw;}
}
void rgba_is(const std::vector<uint8_t>& data,const uint8_t rgba[4],const char* message) {
 for(size_t i=0;i<data.size();++i)require(data[i]==rgba[i%4],message);
}
void clear_image(Surface& s,const float rgba[4]) {
 transition_image(&s,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT);
 VkClearColorValue value{};std::copy(rgba,rgba+4,value.float32);VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT,0,s.mips,0,s.arrayLayers};
 vkCmdClearColorImage(command_buffer(),s.image,s.layout,&value,1,&range);mark_gpu_written(&s);
}
// Two distinct scans over two swaps: exercises both target selection and stale
// frames. The host-side test decodes the PNGs written by the regular dump paths.
uint32_t scan_fixture(uint32_t width, uint32_t height) {
    uint32_t addr = mem::host_alloc(sizeof(GX2::GX2ColorBuffer), 64);
    auto* cb = reinterpret_cast<GX2::GX2ColorBuffer*>(mem::ptr(addr));
    *cb = {};
    cb->surface.dim = Latte::E_DIM::DIM_2D;
    cb->surface.width = cb->surface.pitch = width;
    cb->surface.height = height;
    cb->surface.depth = cb->surface.numLevels = cb->viewNumSlices = 1;
    cb->surface.format = Latte::E_GX2SURFFMT::R8_G8_B8_A8_UNORM;
    cb->surface.imageSize = width * height * 4;
    cb->surface.imagePtr = mem::host_alloc(width * height * 4, 256);
    GX2::GX2InitColorBufferRegs(cb);
    return addr;
}

void scan_dump_check() {
    require(std::getenv("WWHD_NO_RENDER_THREAD"), "scan fixture needs inline GX2 execution");
    set_res_scale(1);
    latch_res_scale();
    const uint32_t tv = scan_fixture(64, 36), drc = scan_fixture(32, 24);
    const float colors[2][4] = {{0, 0, 1, 1}, {0, 1, 0, 1}};
    Cpu cpu{};
    for (unsigned i = 0; i < 2; ++i) {
        // Change slot zero on each frame and check the same register file used by OP_DRAW.
        const uint32_t descriptor = i ? drc : tv;
        cpu.r[3] = descriptor;
        cpu.r[4] = 0;
        imp_gx2_GX2SetColorBuffer(&cpu);
        auto *source = surface_from_color_buffer(descriptor);
        require(source && gx2::regs()[mmCB_COLOR0_BASE] == source->addr &&
                color_target(gx2::regs(), 0) == source,
                "GX2SetColorBuffer and scan copy resolved different fixture targets");
        clear_color(nullptr, tv, colors[i]);
        clear_color(nullptr, drc, colors[1 - i]);
        cpu.r[3] = tv;
        cpu.r[4] = 1;
        imp_gx2_GX2CopyColorBufferToScanBuffer(&cpu);
        cpu.r[3] = drc;
        cpu.r[4] = 4;
        imp_gx2_GX2CopyColorBufferToScanBuffer(&cpu);
        swap();
    }
}

void upload_arena_check() {
 const uint64_t before=R.uploadAllocations;
 auto a=allocate_upload(16,256),b=allocate_upload(16,256);
 require(a.buffer==b.buffer&&a.offset!=b.offset,"arena slices alias or fail pooling");
 require(a.offset%256==0&&b.offset%256==0,"arena alignment failed");
 memset(a.mapped,0x31,16);memset(b.mapped,0x72,16);
 Buffer out=create_readback_buffer(32);
 VkBufferCopy ca{a.offset,0,16},cb{b.offset,16,16};
 auto cmd=command_buffer();vkCmdCopyBuffer(cmd,a.buffer,out.buffer,1,&ca);vkCmdCopyBuffer(cmd,b.buffer,out.buffer,1,&cb);
 VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;barrier.srcQueueFamilyIndex=barrier.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;barrier.buffer=out.buffer;barrier.size=VK_WHOLE_SIZE;
 vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,0,nullptr,1,&barrier,0,nullptr);flush();
 auto bytes=static_cast<uint8_t*>(out.mapped);for(int i=0;i<32;i++)require(bytes[i]==(i<16?0x31:0x72),"arena GPU snapshots corrupted");
 auto reuse=allocate_upload(16,256);require(reuse.buffer==a.buffer&&reuse.offset==a.offset,"arena failed fence reuse");
 require(R.uploadAllocations<=before+1,"arena allocated per slice");defer_buffer(out);command_buffer();flush();
 fprintf(stderr,"[renderer smoke] immutable upload arena GPU snapshots and fence reuse passed\n");
}
std::vector<uint8_t> read_buffer(VkBuffer source,VkDeviceSize offset,uint32_t size) {
 Buffer out=create_readback_buffer(size);
 VkBufferCopy copy{offset,0,size};auto cmd=command_buffer();vkCmdCopyBuffer(cmd,source,out.buffer,1,&copy);
 VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;barrier.srcQueueFamilyIndex=barrier.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;barrier.buffer=out.buffer;barrier.size=VK_WHOLE_SIZE;
 vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,0,nullptr,1,&barrier,0,nullptr);
 try {flush();std::vector<uint8_t> result(static_cast<uint8_t*>(out.mapped),static_cast<uint8_t*>(out.mapped)+size);defer_buffer(out);return result;}
 catch(...){defer_buffer(out);throw;}
}
// Guest buffer cache (WWHD_VK_BUFFER_CACHE=1 only): GPU copies read back from the device after a hit,
// an unannounced CPU write, a GX2Invalidate hint, a save-state reset and for native index data.
void buffer_cache_check() {
 if(!buffer_cache_enabled()){fprintf(stderr,"[renderer smoke] buffer cache off (WWHD_VK_BUFFER_CACHE=1 tests it)\n");return;}
 const uint32_t size=8192,addr=mem::host_alloc(65536,4096);
 for(uint32_t i=0;i<65536;++i)mem::ptr(addr)[i]=uint8_t(i*7+3);
 auto gpu_equals_guest=[&](const UploadSlice& s,uint32_t at,uint32_t n,const char* message) {
  auto bytes=read_buffer(s.buffer,s.offset,n);require(!memcmp(bytes.data(),mem::ptr(at),n),message);
 };
 UploadSlice a,b;
 require(cached_guest_range(addr,size,rprof::kUpVertex,a),"buffer cache refused a static range");
 gpu_equals_guest(a,addr,size,"buffer cache upload differs on the GPU");
 require(cached_guest_range(addr,size,rprof::kUpVertex,b)&&b.buffer==a.buffer&&b.offset==a.offset,"unchanged range was not a hit");
 require(cached_guest_range(addr,size/2,rprof::kUpUbo,b)&&b.offset==a.offset,"sub-range with the same start was not a hit");
 mem::ptr(addr)[size-3]^=0xA5;  // unannounced CPU write: page fault, newer stamp
 require(cached_guest_range(addr,size,rprof::kUpVertex,b)&&b.offset!=a.offset,"written range was not uploaded again");
 gpu_equals_guest(b,addr,size,"re-uploaded range differs on the GPU");
 gpu_equals_guest(b,addr,size,"re-uploaded range changed after a submission");
 a=b;buffer_cache_guest_invalidate(1,addr+16,4);
 require(cached_guest_range(addr,size,rprof::kUpVertex,b)&&b.offset!=a.offset,"GX2Invalidate did not refresh the range");
 a=b;buffer_cache_invalidate_all();
 require(cached_guest_range(addr,size,rprof::kUpVertex,b)&&b.offset!=a.offset,"save-state reset did not refresh the range");
 gpu_equals_guest(b,addr,size,"range after reset differs on the GPU");
 UploadSlice ix;bufcache::Entry* entry=nullptr;
 require(cached_native_indices(addr+size,4096,ix,entry)&&entry&&entry->shadow.size()==4096&&!memcmp(entry->shadow.data(),mem::ptr(addr+size),4096),"index shadow differs");
 gpu_equals_guest(ix,addr+size,4096,"cached index data differs on the GPU");
 command_buffer();flush();require(R.garbageCacheRegions.empty(),"replaced buffer cache regions were not retired");
 fprintf(stderr,"[renderer smoke] buffer cache hit, write fault, GX2Invalidate, reset and index readback passed\n");
}
void asynchronous_submission_check() {
 constexpr uint32_t submissions=10, payloadSize=16, regionSize=payloadSize*3;
 Buffer out=create_readback_buffer(submissions*regionSize);
 std::array<UploadSlice,4> firstSlices{};
 for(uint32_t submission=0;submission<submissions;++submission) {
  auto a=allocate_upload(payloadSize,256),b=allocate_upload(payloadSize,256);
  require(a.buffer==b.buffer&&a.offset!=b.offset,"async submission slices alias");
  if(submission<firstSlices.size())firstSlices[submission]=a;
  else {
   const auto& previous=firstSlices[submission%firstSlices.size()];
   require(a.buffer==previous.buffer&&a.offset==previous.offset,"async slot failed fenced arena reuse");
  }
  for(uint32_t byte=0;byte<payloadSize;++byte) {
   static_cast<uint8_t*>(a.mapped)[byte]=uint8_t(submission*19+byte);
   static_cast<uint8_t*>(b.mapped)[byte]=uint8_t(255-submission*13-byte);
  }
  // A temporary buffer is referenced twice and retired with this submission.
  // Freeing it while queued, or recycling its upload bytes early, corrupts the
  // third output region (and should also trigger Vulkan lifetime validation).
  Buffer temporary=create_buffer(payloadSize,VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  auto cmd=command_buffer();
  VkBufferCopy first{a.offset,submission*regionSize,payloadSize};
  VkBufferCopy second{b.offset,submission*regionSize+payloadSize,payloadSize};
  VkBufferCopy toTemporary{a.offset,0,payloadSize};
  vkCmdCopyBuffer(cmd,a.buffer,out.buffer,1,&first);
  vkCmdCopyBuffer(cmd,b.buffer,out.buffer,1,&second);
  vkCmdCopyBuffer(cmd,a.buffer,temporary.buffer,1,&toTemporary);
  VkBufferMemoryBarrier transfer{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  transfer.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;transfer.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
  transfer.srcQueueFamilyIndex=transfer.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
  transfer.buffer=temporary.buffer;transfer.size=VK_WHOLE_SIZE;
  vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,nullptr,1,&transfer,0,nullptr);
  VkBufferCopy fromTemporary{0,submission*regionSize+payloadSize*2,payloadSize};
  vkCmdCopyBuffer(cmd,temporary.buffer,out.buffer,1,&fromTemporary);
  defer_buffer(temporary);
  flush_async();
 }
 VkBufferMemoryBarrier host{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
 host.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;host.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
 host.srcQueueFamilyIndex=host.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
 host.buffer=out.buffer;host.size=VK_WHOLE_SIZE;
 vkCmdPipelineBarrier(command_buffer(),VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,0,nullptr,1,&host,0,nullptr);
 flush();
 auto* bytes=static_cast<uint8_t*>(out.mapped);
 for(uint32_t submission=0;submission<submissions;++submission)
  for(uint32_t byte=0;byte<payloadSize;++byte) {
   uint32_t offset=submission*regionSize+byte;
   require(bytes[offset]==uint8_t(submission*19+byte),"async upload first snapshot differs");
   require(bytes[offset+payloadSize]==uint8_t(255-submission*13-byte),"async upload second snapshot differs");
   require(bytes[offset+payloadSize*2]==uint8_t(submission*19+byte),"async deferred temporary copy differs");
  }
 for(const auto& slot:R.submissions)
  require(!slot.pending&&slot.garbageBuffers.empty()&&slot.garbageImages.empty(),"async drain left pending resources");
 defer_buffer(out);flush();
 fprintf(stderr,"[renderer smoke] ten async submissions, immutable snapshots, slot wrap and deferred retirement passed\n");
}
// Compare a GPU clear plus a partial flush with a full guest decode through
// the original Latte address library. No expected offsets from the merge code.
void tiled_overlay_check() {
 for(uint32_t mode:{2u,4u,3u,13u}) {
    const bool volume=mode==3 || mode==13;
    SurfaceDesc d{};
    constexpr unsigned capacity=256*1024;
    d.addr=mem::host_alloc(capacity,4096);
    d.width=d.pitch=64;d.height=64;d.slices=volume?4:2;d.dim=volume?2:5;
    d.tileMode=mode;d.swizzle=mode>=4?0x300:0;
    d.format=volume?0x1a:0x11;d.isDepth=!volume;
    auto* dst=find_or_create_surface(d,true);
    const float white[4]={1,1,1,1};
    if(volume)clear_image(*dst,white);
    else {
        transition_image(dst,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT);
        VkClearDepthStencilValue initial{1.0f,255};
        VkImageSubresourceRange range{dst->aspect,0,1,0,d.slices};
        vkCmdClearDepthStencilImage(command_buffer(),dst->image,dst->layout,&initial,1,&range);
        mark_gpu_written(dst);
    }
    memset(mem::ptr(d.addr),0xff,capacity);
    // A non-aligned interval straddling a tile boundary.
    for(unsigned i=0;i<537;++i)mem::ptr(d.addr)[16377+i]=uint8_t(i*29);
    invalidate(0x42,d.addr+16377,537);
    const auto data=d.addr;
    d.addr=mem::host_alloc(capacity,4096);
    memcpy(mem::ptr(d.addr),mem::ptr(data),capacity);
    auto* ref=find_or_create_surface(d,false);
    upload_surface(ref);
    for(unsigned z=0;z<d.slices;++z) {
        if(volume) {
            require(read_image(*ref,VK_IMAGE_ASPECT_COLOR_BIT,4,0,0,z)==
                    read_image(*dst,VK_IMAGE_ASPECT_COLOR_BIT,4,0,0,z),"tiled volume differs from full decode");
        } else {
            for(auto aspect:{VK_IMAGE_ASPECT_DEPTH_BIT,VK_IMAGE_ASPECT_STENCIL_BIT}) {
                const auto bytes=aspect==VK_IMAGE_ASPECT_STENCIL_BIT?1:4;
                require(read_image(*ref,aspect,bytes,0,z)==read_image(*dst,aspect,bytes,0,z),
                        "tiled depth/stencil differs from full decode");
            }
        }
    }
 }
 fprintf(stderr,"[renderer smoke] micro/macro tiled depth and thick volumes match full decode\n");
}
void cpu_overlay_check() {
 // A two-layer target. Exercise byte writes, full depth-only and stencil-only
 // updates at 1x and 2x. The other layer and every other texel must survive.
 for(unsigned scale:{1u,2u})for(uint32_t format:{0x05u,0x0eu,0x11u,0x1cu}) {
    set_res_scale(scale);latch_res_scale();
    SurfaceDesc d{};
    d.addr=mem::host_alloc(65536,4096);d.dim=5;d.width=d.pitch=64;d.height=36;
    d.format=format;d.isDepth=true;d.slices=2;
    auto* s=find_or_create_surface(d,true);
    require(s->extent.width==scale*d.width,"depth overlay scale");
    transition_image(s,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT);
    VkClearDepthStencilValue init{1.0f,0x51};
    VkImageSubresourceRange range{s->aspect,0,1,0,2};
    vkCmdClearDepthStencilImage(command_buffer(),s->image,s->layout,&init,1,&range);
    mark_gpu_written(s);
    const auto b=s->fmt.bytesPerBlock;
    const auto base=d.addr+(d.width*d.height+7)*b;
    memset(mem::ptr(d.addr),0,65536);
    if(s->fmt.stencil) {
        const auto stencil=base+(format==0x11?3:4);
        *mem::ptr(stencil)=0x67;
        invalidate(0x42,stencil,1);
        float previous=0;
        auto values=read_image(*s,VK_IMAGE_ASPECT_DEPTH_BIT,4,0,1);
        memcpy(&previous,&values[7*scale*4],4);
        require(previous==1,"stencil write replaced GPU depth");
    }
    // D16 and D24 lose their low byte only. D32 goes from 1.0 to 0.5.
    const auto byte=base+((format==0x0e||format==0x1c)?2:0);
    invalidate(0x42,byte,1);
    const auto full=base+b;
    invalidate(0x42,full,format==0x05?2:format==0x11?3:4);
    for(unsigned layer=0;layer<2;++layer) {
        auto values=read_image(*s,VK_IMAGE_ASPECT_DEPTH_BIT,format==5?2:4,0,layer);
        std::vector<uint8_t> stencil;
        if(s->fmt.stencil)stencil=read_image(*s,VK_IMAGE_ASPECT_STENCIL_BIT,1,0,layer);
        for(uint32_t y=0;y<s->extent.height;++y)for(uint32_t x=0;x<s->extent.width;++x) {
            bool changed=layer && y<scale && x/scale==7;
            bool cleared=layer && y<scale && x/scale==8;
            const auto i=y*s->extent.width+x;
            if(format==5) {
                uint16_t depth;memcpy(&depth,&values[2*i],2);
                require(depth==(cleared?0:changed?0xff00:0xffff),"D16 partial update corrupted guest depth");
            } else {
                float depth;memcpy(&depth,&values[4*i],4);
                float modified=format==0x11?float(0xffff00)/16777215.0f:0.5f;
                require(depth==(cleared?0.0f:changed?modified:1.0f),"depth aspect or layer overwritten");
            }
            if(s->fmt.stencil)require(stencil[i]==(changed?0x67:0x51),"stencil aspect or layer overwritten");
        }
    }
 }
 set_res_scale(1);latch_res_scale();
 fprintf(stderr,"[renderer smoke] D16/D32/D24S8/D32S8 byte, aspect, scale and layer isolation passed\n");
 SurfaceDesc d{};
 d.addr=mem::host_alloc(65536,4096);d.width=d.pitch=d.height=8;d.slices=4;d.dim=2;d.format=0x1a;
 auto* s=find_or_create_surface(d,true);
 const float green[4]={0,1,0,1};
 clear_image(*s,green);
 memset(mem::ptr(d.addr),73,65536);
 // Span crosses the end of slice 1 and includes one channel of slice 2.
 invalidate(0x42,d.addr+508,5);
 for(unsigned z=0;z<4;++z) {
    auto bytes=read_image(*s,VK_IMAGE_ASPECT_COLOR_BIT,4,0,0,z);
    for(unsigned i=0;i<bytes.size();++i) {
        const unsigned off=z*256+i;
        require(bytes[i]==(off>=508 && off<513?73:(i%2?255:0)),"volume partial update damaged another slice");
    }
 }
 d.addr=mem::host_alloc(65536,4096);
 d.pitch=64;
 auto* pitched=find_or_create_surface(d,true);
 clear_image(*pitched,green);
 const uint32_t last=d.addr+((3*d.height+7)*d.pitch+7)*4;
 memset(mem::ptr(last),19,4);
 invalidate(0x42,last,4);
 auto pixels=read_image(*pitched,VK_IMAGE_ASPECT_COLOR_BIT,4,0,0,3);
 require(pixels[252]==19 && pixels[251]==255,"last padded volume slice not invalidated");
 // A partial write to a packed volume must round-trip the other byte
 // through the matching guest converter, even when its host format is RGBA8.
 for(unsigned fmt:{0x08u,0x0au,0x0bu,0x0cu}) {
    d.addr=mem::host_alloc(65536,4096);d.pitch=8;d.format=fmt;
    auto* packed=find_or_create_surface(d,true);
    const float white[4]={1,1,1,1};
    clear_image(*packed,white);
    const auto pos=d.addr+2*8*8*2+4;
    memset(mem::ptr(d.addr),0,65536);
    *mem::ptr(pos)=0x47;
    invalidate(0x42,pos,1);
    const uint8_t guest[]={0x47,0xff};
    uint8_t expected[4]{};
    convert_row(packed->fmt.convert,guest,expected,1);
    auto actual=read_image(*packed,VK_IMAGE_ASPECT_COLOR_BIT,4,0,0,2);
    require(!memcmp(&actual[8],expected,4) && actual[7]==255 && actual[12]==255,
            "packed volume channel preservation");
 }
 fprintf(stderr,"[renderer smoke] cross-slice volume update and partial channel preservation passed\n");
}
// Scaled depth copies without blits (surfaces.cpp draw_depth_copy). Vulkan makes blits of depth/stencil
// formats optional and Adreno drivers report none for some, so resizing a depth target (a resolution or
// aspect-ratio change) threw there and aborted the game. The draws are forced here on any device and
// checked texel by texel against the nearest-filter mapping, through resample (all depth formats, two
// layers, up and down, a partial region) and through the real resize path of an aspect-ratio change.
void depth_copy_check() {
 auto depthAt=[](uint32_t x,uint32_t y,uint32_t layer){return float((x*7+y*13+layer*5)%97)/96.0f;};
 auto d16At=[](uint32_t x,uint32_t y,uint32_t layer){return uint16_t(x*1031+y*7919+layer*3);};
 auto stencilAt=[](uint32_t x,uint32_t y,uint32_t layer){return uint8_t(x*37+y*11+layer*101);};
 // texel bytes of one aspect of the pattern (depth: D16 as 2 bytes, else a float; stencil: 1 byte)
 auto pattern=[&](const Surface& s,VkImageAspectFlags aspect,uint32_t layer,uint32_t w,uint32_t h){
  const uint32_t bytes=aspect==VK_IMAGE_ASPECT_STENCIL_BIT?1:s.fmt.pixel==VK_FORMAT_D16_UNORM?2:4;
  std::vector<uint8_t> out(size_t(w)*h*bytes);
  for(uint32_t y=0;y<h;++y)for(uint32_t x=0;x<w;++x) {
   uint8_t* p=out.data()+(size_t(y)*w+x)*bytes;
   if(bytes==1)*p=stencilAt(x,y,layer);
   else if(bytes==2){uint16_t v=d16At(x,y,layer);memcpy(p,&v,2);}
   else {float v=depthAt(x,y,layer);memcpy(p,&v,4);}
  }
  return out;
 };
 auto fill=[&](Surface& s,uint32_t layers){
  std::vector<VkImageAspectFlags> aspects{VK_IMAGE_ASPECT_DEPTH_BIT};if(s.fmt.stencil)aspects.push_back(VK_IMAGE_ASPECT_STENCIL_BIT);
  transition_image(&s,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT);
  for(uint32_t layer=0;layer<layers;++layer)for(auto aspect:aspects) {
   auto texels=pattern(s,aspect,layer,s.extent.width,s.extent.height);
   Buffer staging=create_buffer(texels.size(),VK_BUFFER_USAGE_TRANSFER_SRC_BIT,VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   require(staging.mapped!=nullptr,"depth copy staging buffer is not mapped");memcpy(staging.mapped,texels.data(),texels.size());
   VkBufferImageCopy copy{};copy.imageSubresource={aspect,0,layer,1};copy.imageExtent={s.extent.width,s.extent.height,1};
   vkCmdCopyBufferToImage(command_buffer(),staging.buffer,s.image,s.layout,1,&copy);defer_buffer(staging);
  }
  mark_gpu_written(&s);
 };
 // dst's region (0,0)-(dstW,dstH) must hold the nearest source texel of (0,0)-(srcW,srcH); outside it, `outside`
 auto check=[&](Surface& dst,uint32_t srcW,uint32_t srcH,uint32_t dstW,uint32_t dstH,uint32_t layers,const char* what,
                float outsideDepth=0,uint8_t outsideStencil=0){
  // dstW/dstH 0: no region, every texel must hold `outside`
  const float sx=dstW?float(srcW)/float(dstW):0,sy=dstH?float(srcH)/float(dstH):0;
  const uint32_t w=dst.extent.width,h=dst.extent.height;
  for(uint32_t layer=0;layer<layers;++layer) {
   const bool d16=dst.fmt.pixel==VK_FORMAT_D16_UNORM;
   auto depths=read_image(dst,VK_IMAGE_ASPECT_DEPTH_BIT,d16?2:4,0,layer);
   std::vector<uint8_t> stencils;if(dst.fmt.stencil)stencils=read_image(dst,VK_IMAGE_ASPECT_STENCIL_BIT,1,0,layer);
   uint32_t bad=0;
   for(uint32_t y=0;y<h;++y)for(uint32_t x=0;x<w;++x) {
    const size_t i=size_t(y)*w+x;const bool inside=x<dstW&&y<dstH;
    const uint32_t tx=std::min(uint32_t((float(x)+0.5f)*sx),srcW-1),ty=std::min(uint32_t((float(y)+0.5f)*sy),srcH-1);
    if(d16){uint16_t v;memcpy(&v,depths.data()+i*2,2);if(inside&&v!=d16At(tx,ty,layer))++bad;}
    else {float v;memcpy(&v,depths.data()+i*4,4);if(v!=(inside?depthAt(tx,ty,layer):outsideDepth))++bad;}
    if(dst.fmt.stencil&&stencils[i]!=(inside?stencilAt(tx,ty,layer):outsideStencil))++bad;
   }
   if(bad){fprintf(stderr,"[renderer smoke] %s: %u of %u texels differ (layer %u)\n",what,bad,w*h,layer);require(false,what);}
  }
 };
 const auto override=g_depthCopyOverride;g_depthCopyOverride=DepthCopyOverride::Draw;
 const uint32_t sizes[3][2]={{64,37},{17,11},{40,24}};
 for(uint32_t format:{0x05u,0x0Eu,0x11u}) {
  Image src(40,24,format,true,2);require(src.s.extent.width==40&&src.s.extent.height==24,"depth copy source extent differs");
  fill(src.s,2);
  for(auto& size:sizes) {
   Image dst(size[0],size[1],format,true,2);
   resample(&src.s,&dst.s,2);
   check(dst.s,40,24,size[0],size[1],2,"drawn depth copy (resample) differs from the nearest-filter mapping");
  }
  // a partial region from part of the source: the rest of the destination keeps its contents
  if(format!=0x05) {
   Image dst(48,32,format,true,1);
   transition_image(&dst.s,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT);
   VkClearDepthStencilValue value{0.75f,0x33};VkImageSubresourceRange range{dst.s.aspect,0,1,0,1};
   vkCmdClearDepthStencilImage(command_buffer(),dst.s.image,dst.s.layout,&value,1,&range);
   resample(&src.s,&dst.s,1,0.5f,0.75f,30,21);
   check(dst.s,20,18,30,21,1,"drawn partial depth copy differs",0.75f,0x33);
  }
 }
 fprintf(stderr,"[renderer smoke] drawn depth copies (D16, D32F, D32F+S8; layers, up/down, partial) passed\n");
 // the last resort, a device that can neither blit nor draw the format: the scaled copy clears a whole
 // destination (depth 1, stencil 0) and leaves a partial one alone, instead of throwing
 g_depthCopyOverride=DepthCopyOverride::Unsupported;
 {
  Image src(40,24,0x11,true,1);fill(src.s,1);
  Image dst(64,37,0x11,true,1);resample(&src.s,&dst.s,1);
  check(dst.s,40,24,0,0,1,"unscalable depth copy did not clear the destination",1.0f,0);
  Image part(48,32,0x11,true,1);
  transition_image(&part.s,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT);
  VkClearDepthStencilValue value{0.75f,0x33};VkImageSubresourceRange range{part.s.aspect,0,1,0,1};
  vkCmdClearDepthStencilImage(command_buffer(),part.s.image,part.s.layout,&value,1,&range);
  resample(&src.s,&part.s,1,0.5f,0.75f,30,21);
  check(part.s,20,18,0,0,1,"unscalable partial depth copy changed the destination",0.75f,0x33);
 }
 g_depthCopyOverride=DepthCopyOverride::Draw;
 fprintf(stderr,"[renderer smoke] unscalable depth copies clear (whole) or keep (partial) the destination\n");
 // the resize itself: a screen-shaped depth/stencil target, then a 21:9 aspect ratio and a 2x resolution
 SurfaceDesc d;d.addr=mem::host_alloc(64*36*8,256);d.width=64;d.height=36;d.pitch=64;d.format=0x11;d.isDepth=true;d.dim=1;d.slices=1;
 Surface* target=find_or_create_surface(d,true);
 require(target&&target->extent.width==64&&target->extent.height==36,"depth target extent differs");
 fill(*target,1);
 set_frame_aspect(21.0f/9.0f);latch_res_scale();
 require(find_or_create_surface(d,true)==target&&target->extent.width==84&&target->extent.height==36,"aspect change did not rescale the depth target");
 check(*target,64,36,84,36,1,"depth target after an aspect-ratio change differs");
 fill(*target,1);
 set_res_scale(2);latch_res_scale();
 require(find_or_create_surface(d,true)==target&&target->extent.width==168&&target->extent.height==72,"resolution change did not rescale the depth target");
 check(*target,84,36,168,72,1,"depth target after a resolution change differs");
 set_frame_aspect(16.0f/9.0f);set_res_scale(1);latch_res_scale();
 require(find_or_create_surface(d,true)==target&&target->extent.width==64,"depth target did not return to its guest size");
 g_depthCopyOverride=override;
 fprintf(stderr,"[renderer smoke] depth/stencil target resized by aspect ratio and resolution without blits passed\n");
}
// Volume render targets (issue #53, the Picto Box): the game renders 8x8x8 colour-grading volumes
// slice by slice (GX2 colour buffers of a 3D surface, the view selecting the slice) and samples them
// as 3D textures. The render target must be a volume whose slices are attachments, and the sampled
// lookup must return it (a 2D render target at that address made the 3D view throw).
void volume_target_check() {
 if(!R.imageView2DOn3DImage){fprintf(stderr,"[renderer smoke] volume render targets skipped (no imageView2DOn3DImage)\n");return;}
 const uint32_t w=8,h=8,depth=4,slice=2;
 std::vector<uint32_t> regs(0x10000,0);
 uint32_t addr=mem::host_alloc(w*h*depth*4,256);
 regs[mmCB_COLOR0_BASE]=addr;regs[mmCB_COLOR0_INFO]=0x1Au<<2;  // RGBA8 unorm
 regs[mmCB_COLOR0_TILE]=w|(depth<<16)|gx2::kColorTarget3D;regs[mmCB_COLOR0_FRAG]=h;regs[mmCB_COLOR0_VIEW]=slice;
 uint32_t selected=~0u;Surface* s=color_target(regs.data(),0,&selected);
 require(s&&s->imageType==VK_IMAGE_TYPE_3D&&s->extent.depth==depth&&s->arrayLayers==1,"volume colour target is not a 3D image");
 require(selected==slice,"volume colour target slice differs");
 const float blue[4]={0,0,1,1};clear_image(*s,blue);
 transition_image(s,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
 VkRenderingAttachmentInfo target{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};target.imageView=layer_view(s,selected);target.imageLayout=s->layout;
 target.loadOp=VK_ATTACHMENT_LOAD_OP_CLEAR;target.storeOp=VK_ATTACHMENT_STORE_OP_STORE;target.clearValue.color.float32[1]=1;target.clearValue.color.float32[3]=1;
 VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};ri.renderArea.extent={w,h};ri.layerCount=1;ri.colorAttachmentCount=1;ri.pColorAttachments=&target;
 auto cmd=command_buffer();vkCmdBeginRendering(cmd,&ri);R.rendering=true;end_encoder();mark_gpu_written(s);
 auto read_slice=[&](uint32_t z) {
  Buffer b=create_readback_buffer(w*h*4);
  transition_image(s,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT);
  VkBufferImageCopy copy{};copy.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1};copy.imageOffset={0,0,int32_t(z)};copy.imageExtent={w,h,1};
  auto c=command_buffer();vkCmdCopyImageToBuffer(c,s->image,s->layout,b.buffer,1,&copy);
  VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;barrier.srcQueueFamilyIndex=barrier.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;barrier.buffer=b.buffer;barrier.size=VK_WHOLE_SIZE;
  vkCmdPipelineBarrier(c,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,0,nullptr,1,&barrier,0,nullptr);
  try {flush();std::vector<uint8_t> result(w*h*4);memcpy(result.data(),b.mapped,result.size());defer_buffer(b);return result;}
  catch(...){defer_buffer(b);throw;}
 };
 const uint8_t greenBytes[4]={0,255,0,255},blueBytes[4]={0,0,255,255};
 rgba_is(read_slice(slice),greenBytes,"volume slice render differs");
 rgba_is(read_slice(slice-1),blueBytes,"volume render wrote outside its slice");
 // sampled as a volume (DIM_3D), it is this render target; a 2D sampled view never gets it
 SurfaceDesc volume;volume.addr=addr;volume.width=w;volume.height=h;volume.slices=depth;volume.pitch=w;volume.format=0x1a;volume.dim=2;
 require(find_or_create_surface(volume,false)==s,"sampled volume is not the rendered volume");
 uint32_t textureWords[7]={2,0,0,0,(0u<<16)|(1u<<19)|(2u<<22)|(3u<<25),0,0};
 require(sampled_texture_view(s,textureWords)!=VK_NULL_HANDLE,"sampled volume view creation failed");
 SurfaceDesc flat=volume;flat.slices=1;flat.dim=1;
 Surface* other=find_or_create_surface(flat,false);
 require(other&&other!=s&&other->imageType==VK_IMAGE_TYPE_2D,"a 2D sampled view got the rendered volume");
 fprintf(stderr,"[renderer smoke] volume render target slice, clear isolation and 3D sampling passed\n");
}
// Exercise texture selection through the actual fragment shader, not just view handles.
uint8_t triangle(Surface& s,Surface* tex=nullptr,const uint32_t* words=nullptr,const UploadSlice* input=nullptr) {
 struct Resources {
  VkShaderModule vs=VK_NULL_HANDLE,ps=VK_NULL_HANDLE;VkPipelineLayout layout=VK_NULL_HANDLE;VkPipeline pipeline=VK_NULL_HANDLE;
  VkDescriptorSetLayout dsl{}; VkSampler sampler{};
  ~Resources(){if(sampler)vkDestroySampler(R.device,sampler,nullptr);if(dsl)vkDestroyDescriptorSetLayout(R.device,dsl,nullptr);if(pipeline)vkDestroyPipeline(R.device,pipeline,nullptr);if(layout)vkDestroyPipelineLayout(R.device,layout,nullptr);if(vs)vkDestroyShaderModule(R.device,vs,nullptr);if(ps)vkDestroyShaderModule(R.device,ps,nullptr);}
 } objects;
 auto module=[&](const char* glsl,bool vertex,VkShaderModule& result) {
  std::string error;auto words=vk::compile_glsl(glsl,vertex,&error);if(words.empty())throw std::runtime_error("smoke GLSL compilation: "+error);
  VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};ci.codeSize=words.size()*4;ci.pCode=words.data();vk_check(vkCreateShaderModule(R.device,&ci,nullptr,&result),"smoke shader module");
 };
 module(input?"#version 450\nlayout(location=0) in vec2 p;void main(){gl_Position=vec4(p,0,1);}":
        "#version 450\nvoid main(){vec2 p[3]=vec2[3](vec2(-0.8,-0.8),vec2(0.8,-0.8),vec2(0,0.8));gl_Position=vec4(p[gl_VertexIndex],0,1);}",true,objects.vs);
 module(tex ? "#version 450\nlayout(set=0,binding=0) uniform sampler2DArray tex;layout(location=0) out vec4 color;void main(){color=texelFetch(tex,ivec3(0),0);}" : "#version 450\nlayout(location=0) out vec4 color;void main(){color=vec4(1,0,0,1);}",false,objects.ps);
 VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
 VkDescriptorSet set{};
 if(tex){
 VkDescriptorSetLayoutBinding binding{0,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr};
 VkDescriptorSetLayoutCreateInfo sl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};sl.bindingCount=1;sl.pBindings=&binding;
 vk_check(vkCreateDescriptorSetLayout(R.device,&sl,nullptr,&objects.dsl),"new layout");
 VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};si.maxLod=1;
vk_check(vkCreateSampler(R.device,&si,nullptr,&objects.sampler),"sampler");
 transition_image(tex,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT);
 auto view=sampled_texture_view(tex,words);
 VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};ai.descriptorPool=R.descriptorPool;ai.descriptorSetCount=1;ai.pSetLayouts=&objects.dsl;
 vk_check(vkAllocateDescriptorSets(R.device,&ai,&set),"allocate");
 VkDescriptorImageInfo image{objects.sampler,view,tex->layout};
 VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};write.dstSet=set;write.descriptorCount=1;write.descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;write.pImageInfo=&image;
 vkUpdateDescriptorSets(R.device,1,&write,0,nullptr);
  layout.setLayoutCount=1;layout.pSetLayouts=&objects.dsl;
 }
 vk_check(vkCreatePipelineLayout(R.device,&layout,nullptr,&objects.layout),"smoke pipeline layout");
 VkPipelineShaderStageCreateInfo stages[2]{};
 for(auto& stage:stages){stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;stage.pName="main";}
 stages[0].stage=VK_SHADER_STAGE_VERTEX_BIT;stages[0].module=objects.vs;stages[1].stage=VK_SHADER_STAGE_FRAGMENT_BIT;stages[1].module=objects.ps;
 VkPipelineVertexInputStateCreateInfo vertex{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
 VkVertexInputBindingDescription binding{0,24,VK_VERTEX_INPUT_RATE_VERTEX};
 VkVertexInputAttributeDescription position{0,0,VK_FORMAT_R32G32_SFLOAT,0};
 if(input) {
    vertex.vertexBindingDescriptionCount=vertex.vertexAttributeDescriptionCount=1;
    vertex.pVertexBindingDescriptions=&binding;vertex.pVertexAttributeDescriptions=&position;
 }
 VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};assembly.topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
 VkViewport viewport{0,0,float(s.extent.width),float(s.extent.height),0,1};VkRect2D scissor{{0,0},{s.extent.width,s.extent.height}};
 VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};vp.viewportCount=vp.scissorCount=1;vp.pViewports=&viewport;vp.pScissors=&scissor;
 VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};raster.polygonMode=VK_POLYGON_MODE_FILL;raster.cullMode=VK_CULL_MODE_NONE;raster.frontFace=VK_FRONT_FACE_COUNTER_CLOCKWISE;raster.lineWidth=1;
 VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};ms.rasterizationSamples=VK_SAMPLE_COUNT_1_BIT;
 VkPipelineColorBlendAttachmentState attachment{};attachment.colorWriteMask=0xf;
 VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};blend.attachmentCount=1;blend.pAttachments=&attachment;
 VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};rendering.colorAttachmentCount=1;rendering.pColorAttachmentFormats=&s.fmt.pixel;
 VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};info.pNext=&rendering;info.stageCount=2;info.pStages=stages;info.pVertexInputState=&vertex;info.pInputAssemblyState=&assembly;info.pViewportState=&vp;info.pRasterizationState=&raster;info.pMultisampleState=&ms;info.pColorBlendState=&blend;info.layout=objects.layout;
 vk_check(vkCreateGraphicsPipelines(R.device,R.pipelineCache,1,&info,nullptr,&objects.pipeline),"smoke triangle pipeline");
 R.pipelineCacheDirty=true;
 R.pipelineCacheChangedFrame=R.frame;
 transition_image(&s,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
 VkRenderingAttachmentInfo target{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};target.imageView=layer_view(&s,0);target.imageLayout=s.layout;target.loadOp=VK_ATTACHMENT_LOAD_OP_CLEAR;target.storeOp=VK_ATTACHMENT_STORE_OP_STORE;target.clearValue.color.float32[3]=1;
 VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};ri.renderArea=scissor;ri.layerCount=1;ri.colorAttachmentCount=1;ri.pColorAttachments=&target;
 auto cmd=command_buffer();vkCmdBeginRendering(cmd,&ri);R.rendering=true;vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,objects.pipeline);
 if(tex)vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,objects.layout,0,1,&set,0,nullptr);
 if(input)vkCmdBindVertexBuffers(cmd,0,1,&input->buffer,&input->offset);
 vkCmdDraw(cmd,3,1,0,0);end_encoder();mark_gpu_written(&s);
 if(input)finish_stream_output();
 flush();
 auto pixels=read_image(s,VK_IMAGE_ASPECT_COLOR_BIT,4);
 size_t center=(size_t(s.extent.height/2)*s.extent.width+s.extent.width/2)*4;
 if(tex)return pixels[center];
 require(pixels[center]==255&&pixels[center+1]==0&&pixels[center+2]==0&&pixels[center+3]==255,"triangle center pixel differs");
 require(pixels[0]==0&&pixels[1]==0&&pixels[2]==0&&pixels[3]==255,"triangle background pixel differs");
 size_t red=0;for(size_t i=0;i<pixels.size();i+=4)if(pixels[i]==255)++red;
 require(red>size_t(s.extent.width)*s.extent.height/5&&red<size_t(s.extent.width)*s.extent.height/2,"triangle rasterized area differs");
 fprintf(stderr,"[renderer smoke] generated GLSL triangle/readback passed (%zu red pixels)\n",red);
 return pixels[center];
}
// Feed an actual Latte ES, GS and copy program to the renderer. The ES
// exports R0.xyzw. The GS reads each input through VFETCH and emits a
// programmable sequence. The copy program routes one parameter to two slots.
void geometry_stream_check(uint32_t* r, uint32_t indices, uint32_t out0, uint32_t out1) {
 if(!R.enabledFeatures.geometryShader) {
    fprintf(stderr,"[renderer smoke] no geometry shader support, skipping geometry exports\n");
    return;
 }
 const auto alloc=[] { auto p=mem::host_alloc(4096,256);memset(mem::ptr(p),0,4096);return p; };
 const auto es=alloc(),gs=alloc(),copy=alloc(),obj=alloc(),vs=alloc();
 const uint32_t esProgram[]={0xc0000000u,(0x26u<<23)|(1u<<21)|0xf003u};
 memcpy(mem::ptr(es),esProgram,sizeof(esProgram));
 st32(vs+0xd0,sizeof(esProgram));st32(vs+0xd4,es);st32(vs+0xd8,2);
 gx2::bind_vertex_shader_regs(r,vs);
 constexpr uint32_t xyzw=(1u<<12)|(2u<<15)|(3u<<18);
 const uint32_t copyProgram[]={4,2u<<23,1u<<15,(0x20u<<23)|0x9003u,
                                1u<<15,(0x21u<<23)|(1u<<21)|0x1000u,0,0,0x9f40,xyzw|1,0,0};
 memcpy(mem::ptr(copy),copyProgram,sizeof(copyProgram));
 st32(obj+8,3);st32(obj+20,4);st32(obj+72,3);
 st32(obj+0x50,gs);st32(obj+0x88,32);st32(obj+0x8c,1);
 st32(obj+0x90,24);st32(obj+0x94,4);
 // GX2RBuffer form for the copy shader, direct program pointer for the GS.
 st32(obj+0xb4,4);st32(obj+0xb8,std::size(copyProgram));st32(obj+0xbc,copy);
 const auto load=[](uint32_t p) {uint32_t value;memcpy(&value,mem::ptr(p),4);return value;};
 const auto run=[&](uint32_t input,uint32_t mode,std::vector<int> sequence,
                    std::vector<uint32_t> expected,bool indexed=true) {
    const uint32_t width=input==1?1:input==2?2:3;
    const uint16_t ids[]={5,2,7,4,1,6};
    memcpy(mem::ptr(indices),ids,sizeof(ids));
    std::vector<uint32_t> prog={0,(1u<<23)|((width-1)<<10)};
    unsigned emit=0;
    for(int id:sequence) {
        // Negative entries emit and cut. A zero is a standalone cut.
        if(id)prog.insert(prog.end(),{0xc0000000u|(uint32_t(std::abs(id))<<15)|(4*emit++),(0x26u<<23)|0xf003u});
        prog.insert(prog.end(),{0,(id>0?0x15u:id<0?0x16u:0x17u)<<23});
    }
    prog.back()|=1u<<21;
    while(prog.size()%4)prog.push_back(0);
    prog[0]=prog.size()/2;
    for(unsigned i=0;i<width;++i)prog.insert(prog.end(),{0x9f40u|(i<<24),xyzw|(i+1),0,0});
    memcpy(mem::ptr(gs),prog.data(),prog.size()*4);
    st32(obj+4,mode);st32(obj+0x4c,prog.size()*4);
    gx2::bind_geometry_shader_regs(r,obj);
    require(r[mmSQ_PGM_START_ES]==es/256 && r[mmSQ_PGM_START_GS]==gs/256 &&
            r[mmSQ_PGM_START_VS]==copy/256 && r[mmSQ_PGM_START_VS+1]==sizeof(copyProgram)/8 &&
            r[mmVGT_STRMOUT_VTX_STRIDE_0]==6,"GX2 geometry shader registers");
    memset(mem::ptr(out0),0xa5,4096);memset(mem::ptr(out1),0xa5,4096);
    r[mmVGT_STRMOUT_BUFFER_BASE_0]=out0>>8;r[mmVGT_STRMOUT_BUFFER_OFFSET_0]=8;
    r[mmVGT_STRMOUT_BUFFER_BASE_1]=out1>>8;r[mmVGT_STRMOUT_BUFFER_OFFSET_1]=4;
    r[mmVGT_STRMOUT_BUFFER_SIZE_0]=1024;r[mmVGT_STRMOUT_BUFFER_SIZE_1]=8;
    const uint32_t packet[]={gx2::OP_DRAW_INDEXED|(6u<<8),0xc0000000u|input,2*width,0,indices,1,2};
    const uint32_t plain[]={gx2::OP_DRAW|(4u<<8),0xc0000000u|input,2*width,1,2};
    const auto resolves=R.streamResolves;
    if(indexed)gx2::execute(packet,std::size(packet));else gx2::execute(plain,std::size(plain));
    const bool direct=mode==0 || sequence.size()==mode+1;
    if(async_stream_enabled() && direct && !expected.empty())
        require(stream_output_pending() && resolves==R.streamResolves,"fixed GS export forced CPU wait");
    const auto n=expected.size()*4;
    const auto capacity=7/(mode+1)*(mode+1);
    require(r[mmVGT_STRMOUT_BUFFER_OFFSET_0]==8+24*n,"geometry output count");
    require(r[mmVGT_STRMOUT_BUFFER_OFFSET_1]==4+4*std::min<size_t>(n,capacity),"geometry clipped count");
    finish_stream_output();
    for(unsigned i=0;i<n;++i) {
        auto p=out0+8+24*i;
        auto idx=(i/expected.size()%2)*width+expected[i%expected.size()];
        auto value=1+(indexed?ids[idx]:idx);
        require(load(p)==value && load(p+12)==i/(expected.size()*2),"geometry vertex order or instance");
        require(load(p+4)==0xa5a5a5a5 && load(p+20)==0xa5a5a5a5,"geometry mask or stride");
        if(i<capacity)require(load(out1+4+4*i)==value,"geometry copy route");
    }
    require(load(out0+8+n*24)==0xa5a5a5a5 && load(out1+4+4*capacity)==0xa5a5a5a5,"geometry overrun");
 };
 run(1,0,{1,1},{0,0});
 run(2,1,{1,2},{0,1});
 run(4,2,{1,2,3},{0,1,2});
 run(2,1,{1,2,1},{0,1,1,0},false);
 run(4,2,{1,2,3,1},{0,1,2,2,1,0});
 run(4,2,{1,-2,3,2,1},{2,1,0});
 run(4,1,{1,2,0,3,1},{0,1,2,0});
 run(4,2,{1,2},{});
 // Bad shader ranges, malformed VFETCH clauses and undersized slot stride.
 // Reuse the same addresses after restoring bytes to check cache recovery.
 const uint32_t badPacket[]={gx2::OP_DRAW|(4u<<8),0xc0000004u,3,1,1};
 const auto submitted=R.streamSubmissions;
 for(unsigned fault=0;fault<6;++fault) {
    const auto savedGS=load(gs),savedCopy=load(copy);
    const uint32_t invalid=0xfffffff0;
    gx2::bind_geometry_shader_regs(r,obj);
    if(fault==0)r[mmSQ_GS_VERT_ITEMSIZE]=0;
    if(fault==1)r[mmSQ_PGM_START_VS]=0;
    if(fault==2)r[mmVGT_STRMOUT_VTX_STRIDE_0]=1;
    if(fault==3)memcpy(mem::ptr(copy),&invalid,4);
    if(fault==4)memcpy(mem::ptr(gs),&invalid,4);
    if(fault==5)r[mmSQ_PGM_START_GS]=0x1000000;
    gx2::execute(badPacket,std::size(badPacket));
    require(submitted==R.streamSubmissions && r[mmVGT_STRMOUT_BUFFER_OFFSET_0]==8 &&
            r[mmVGT_STRMOUT_BUFFER_OFFSET_1]==4,"bad GS descriptors changed stream state");
    memcpy(mem::ptr(gs),&savedGS,4);memcpy(mem::ptr(copy),&savedCopy,4);
 }
 run(4,2,{1,2,3},{0,1,2});
 fprintf(stderr,"[renderer smoke] geometry guards, cache recovery and fixed-count forwarding passed\n");
 fprintf(stderr,"[renderer smoke] geometry ES/GS/copy, instances, points, lines, triangles, cuts and masked slots passed\n");
}

// Real GX2 command and Latte translation, including R0 (guest vertex and
// instance IDs), vertex-rate R1 and instance-rate R2. Slot 0 leaves holes;
// slot 1 runs out of space mid-instance.
void indexed_stream_check() {
 if(!R.enabledFeatures.vertexPipelineStoresAndAtomics)return;
 if(const auto* e=getenv("WWHD_VK_STREAM_OUT");e && !strcmp(e,"0"))return;
 auto* r=gx2::regs();
 std::vector<uint32_t> saved(r,r+gx2::kNumRegs);
 std::fill_n(r,gx2::kNumRegs,0);
 const auto alloc=[] { return mem::host_alloc(4096,256); };
 const auto fs=alloc(),vs=alloc(),vertices=alloc(),perInstance=alloc(),indices=alloc();
 const auto out0=alloc(),out1=alloc();
 const uint32_t fetch[]={0x57574653,2,0,0,0,4,0x105,0x00010203,0x10101,0,0x10105,0x00010203};
 for(unsigned i=0;i<std::size(fetch);++i)st32(fs+4*i,fetch[i]);
 // MEM_STREAM0_WRITE R0.xw, MEM_STREAM0_WRITE R1.x at word 4,
 // MEM_STREAM1_WRITE R2.x with END_OF_PROGRAM.
 const uint32_t program[]={0,(0x20u<<23)|0x9003u,
                           (1u<<15)|4u,(0x20u<<23)|0x1000u,
                           2u<<15,(0x21u<<23)|(1u<<21)|0x1000u};
 memcpy(mem::ptr(vs),program,sizeof(program));
 r[mmSQ_PGM_START_FS]=fs>>8;r[mmSQ_PGM_START_VS]=vs>>8;
 r[mmSQ_PGM_START_VS+1]=sizeof(program)/8;
 std::fill_n(r+mmSQ_VTX_SEMANTIC_0,32,0xffu);
 r[mmSQ_VTX_SEMANTIC_0]=0;r[mmSQ_VTX_SEMANTIC_1]=1;
 r[Latte::REGADDR::PA_CL_CLIP_CNTL]=1u<<22;
 r[mmVGT_STRMOUT_EN]=1;r[mmVGT_STRMOUT_BUFFER_EN]=3;
 const auto bind=[&](uint32_t slot,uint32_t addr,uint32_t stride,uint32_t n) {
    auto* b=r+mmSQ_VTX_ATTRIBUTE_BLOCK_START+slot*7;
    b[0]=addr;b[1]=stride*n-1;b[2]=stride<<11;
 };
 bind(0,vertices,8,16);bind(1,perInstance,4,2);
 for(unsigned i=0;i<16;++i) {
    uint32_t value=1200+i;
    memcpy(mem::ptr(vertices)+i*8+4,&value,4);
 }
 const uint32_t inst[]={440,550};memcpy(mem::ptr(perInstance),inst,sizeof(inst));
 r[mmVGT_STRMOUT_BUFFER_BASE_0]=out0>>8;r[mmVGT_STRMOUT_VTX_STRIDE_0]=6;
 r[mmVGT_STRMOUT_BUFFER_SIZE_0]=512;
 r[mmVGT_STRMOUT_BUFFER_BASE_1]=out1>>8;r[mmVGT_STRMOUT_VTX_STRIDE_1]=1;
 r[mmVGT_STRMOUT_BUFFER_SIZE_1]=8;
 const auto load=[](uint32_t p) {uint32_t value;memcpy(&value,mem::ptr(p),4);return value;};
 const auto reset=[&] {
    memset(mem::ptr(out0),0xa5,4096);memset(mem::ptr(out1),0xa5,4096);
    r[mmVGT_STRMOUT_BUFFER_OFFSET_0]=8;r[mmVGT_STRMOUT_BUFFER_OFFSET_1]=4;
 };
 const auto check=[&](const std::vector<uint32_t>& expected,unsigned width=1) {
    size_t count=expected.size()*2;
    require(r[mmVGT_STRMOUT_BUFFER_OFFSET_0]==8+count*24,"stream vertex cursor");
    const auto capacity=7/width*width;
    require(r[mmVGT_STRMOUT_BUFFER_OFFSET_1]==4+std::min<size_t>(capacity,count)*4,"stream instance cursor");
    finish_stream_output();
    for(unsigned i=0;i<count;++i) {
        const auto p=out0+8+i*24;
        const auto id=expected[i%expected.size()],instance=uint32_t(i/expected.size());
        require(load(p)==id && load(p+12)==instance,"guest vertex or instance ID changed");
        require(load(p+16)==1200+id,"indexed vertex attribute fetch");
        require(load(p+4)==0xa5a5a5a5 && load(p+20)==0xa5a5a5a5,"masked export changed padding");
        if(i<capacity)require(load(out1+4+i*4)==inst[instance],"instance input was indexed");
    }
    require(load(out0+4)==0xa5a5a5a5 && load(out0+8+count*24)==0xa5a5a5a5 &&
            load(out1+4+capacity*4)==0xa5a5a5a5,"stream export escaped its byte range");
 };
 stream_batch(true);
 reset();
 const uint32_t plain[]={gx2::OP_DRAW|(4u<<8),0xc0000001u,3,2,2};
 gx2::execute(plain,std::size(plain));
 check({2,3,4});
 fprintf(stderr,"[renderer smoke] non-indexed Latte stream control passed\n");
 for(uint32_t type:{0u,1u,4u,9u}) {
    const auto run=[&](uint32_t prim,std::vector<uint32_t> input,int32_t base,bool restart,
                       const std::vector<uint32_t>& expected) {
        reset();
        r[mmVGT_MULTI_PRIM_IB_RESET_EN]=restart;
        r[Latte::REGADDR::VGT_MULTI_PRIM_IB_RESET_INDX]=13;
        const uint32_t bytes=type==0||type==4?2:4;
        for(unsigned i=0;i<input.size();++i) {
            uint32_t word=input[i];
            if(type==4)word=__builtin_bswap16(word);
            if(type==9)word=__builtin_bswap32(word);
            memcpy(mem::ptr(indices)+bytes*i,&word,bytes);
        }
        const uint32_t packet[]={gx2::OP_DRAW_INDEXED|(6u<<8),0xc0000000u|prim,
            uint32_t(input.size()),type,indices,uint32_t(base),2};
        gx2::execute(packet,std::size(packet));
        check(expected,prim==1?1:prim==2||prim==3||prim==0x12?2:3);
    };
    run(1,{5,2,5,0,13},1,false,{6,3,6,1,14});
    run(6,{7,4,7,13,6,3,8},-2,true,{5,2,5,4,1,6});
    run(3,{13,13},0,true,{});
    run(5,{4,0,3,4},0,false,{4,0,3,4,3,4});
    run(0x13,{9,5,5,4},0,false,{9,5,5,9,5,4});
    run(0x14,{1,2,3,4,5,6,7},0,false,{1,2,3,2,4,3,3,4,5,4,6,5});
    run(0x12,{2,3,4,13,6,7},0,true,{2,3,3,4,4,2,6,7,7,6});
    run(6,{2,3,4,5,6,13,7,8,9},0,true,{2,3,4,4,3,5,4,5,6,7,8,9});
    run(5,{2,3,13,4,5,6,7},0,true,{4,5,6,4,6,7});
    run(4,{2,3,13,4,5,6,7},0,true,{4,5,6});
    run(2,{2,3,4,13,5},0,true,{2,3});
    run(3,{2,3,4,5,13,6},0,true,{2,3,3,4,4,5});
    run(3,{13,13,2,4,13,13,7,5,13},0,true,{2,4,7,5});
    run(4,{1,2,3},2,false,{3,4,5});
    if(type==1||type==9)run(1,{65538,65536,65538},-65536,false,{2,0,2});
    else run(1,{65535,65533,65535},-65533,false,{2,0,2});
 }
 reset();
 const uint32_t strip[]={gx2::OP_DRAW|(4u<<8),0xc0000006u,5,2,2};
 gx2::execute(strip,std::size(strip));
 check({2,3,4,4,3,5,4,5,6},3);
 fprintf(stderr,"[renderer smoke] assembled primitives, split restarts, winding, tails and whole-primitive clipping passed\n");
 // The second indexed draw consumes the previous draw's exported R1.x.
 // Its data starts 16 bytes into each 24-byte output record, while the
 // fetch program reads at offset four. Both output slots move to avoid aliasing.
 reset();
 r[mmVGT_MULTI_PRIM_IB_RESET_EN]=0;
 gx2::execute(plain,std::size(plain));
 const auto oldGathers=R.indexedGpuGathers,oldResolves=R.streamResolves;
 const auto chained0=alloc(),chained1=alloc();
 bind(0,out0+8+12,24,5);
 r[mmVGT_STRMOUT_BUFFER_BASE_0]=chained0>>8;r[mmVGT_STRMOUT_BUFFER_OFFSET_0]=0;
 r[mmVGT_STRMOUT_BUFFER_BASE_1]=chained1>>8;r[mmVGT_STRMOUT_BUFFER_OFFSET_1]=0;
 // Force more than one batch of noncontiguous VkBufferCopy regions.
 r[mmVGT_STRMOUT_BUFFER_SIZE_0]=1024;
 std::array<uint16_t,131> order{};
 for(unsigned i=0;i<order.size();++i)order[i]=(i%2)?0:2;
 memcpy(mem::ptr(indices),order.data(),sizeof(order));
 const uint32_t follow[]={gx2::OP_DRAW_INDEXED|(6u<<8),0xc0000001u,uint32_t(order.size()),0,indices,0,1};
 gx2::execute(follow,std::size(follow));
 if(async_stream_enabled())require(R.indexedGpuGathers==oldGathers+1 && R.streamResolves==oldResolves,
                                    "indexed GPU consumer synchronized through the CPU");
 finish_stream_output();
 for(unsigned i=0;i<order.size();++i) {
    auto p=chained0+i*24;
    require(load(p)==order[i] && load(p+16)==1202u+order[i],"indexed stream chain lost vertex data");
 }
 // Invalid guest ranges and a negative effective vertex are rejected before
 // submitting GPU work or changing either cursor.
 const auto submitted=R.streamSubmissions;
 const auto cursor0=r[mmVGT_STRMOUT_BUFFER_OFFSET_0],cursor1=r[mmVGT_STRMOUT_BUFFER_OFFSET_1];
 for(unsigned invalid=0;invalid<5;++invalid) {
    auto bad=std::to_array(follow);
    if(invalid==0)bad[5]=uint32_t(-1);
    if(invalid==1)bad[4]=0xfffffffe;
    if(invalid==2)bad[3]=3;
    if(invalid==3)bad[5]=100;
    if(invalid==4)bad[4]=0;
    gx2::execute(bad.data(),bad.size());
    require(submitted==R.streamSubmissions && r[mmVGT_STRMOUT_BUFFER_OFFSET_0]==cursor0 &&
            r[mmVGT_STRMOUT_BUFFER_OFFSET_1]==cursor1,"invalid indexed stream advanced a cursor");
 }
 fprintf(stderr,"[renderer smoke] indexed producer/consumer GPU gathers=%llu, invalid range guards passed\n",
         (unsigned long long)(R.indexedGpuGathers-oldGathers));
 bind(0,vertices,8,16);
 geometry_stream_check(r,indices,out0,out1);
 stream_batch(false);
 std::copy(saved.begin(),saved.end(),r);
 vk::reset_shader_memoization();
 fprintf(stderr,"[renderer smoke] indexed Latte exports, duplicate IDs, LE/BE 16/32, restart, base, instances and clipping passed\n");
}
// Same 24-byte stride and 62,424-byte prefix seen on the world map.
// Emit vertices in an SSBO, then draw from that buffer before guest writeback.
void stream_forward_check(Surface& target) {
 if(!R.enabledFeatures.vertexPipelineStoresAndAtomics) {
    fprintf(stderr,"[renderer smoke] stream-out skipped: vertex stores unsupported\n");
    return;
 }
 constexpr uint32_t bytes=62424;
 const auto address=mem::host_alloc(4*65536,4096);
 struct Objects {
    VkShaderModule module{};VkDescriptorSetLayout set{};VkPipelineLayout layout{};VkPipeline pipeline{};
    ~Objects() {
        flush();
        if(pipeline)vkDestroyPipeline(R.device,pipeline,nullptr);
        if(layout)vkDestroyPipelineLayout(R.device,layout,nullptr);
        if(set)vkDestroyDescriptorSetLayout(R.device,set,nullptr);
        if(module)vkDestroyShaderModule(R.device,module,nullptr);
    }
 } o;
 const char* shader=R"(#version 450
 layout(set=0,binding=0,std430) buffer Output { float values[]; };
 void main() {
     int i=gl_VertexIndex;
     vec2 p[3]=vec2[3](vec2(-0.8,-0.8),vec2(0.8,-0.8),vec2(0,0.8));
     values[i*6]=p[i].x;
     values[i*6+1]=p[i].y;
     if(i==0) values[15605]=17.0;
     gl_Position=vec4(p[i],0,1);
 })";
 std::string error;
 auto words=vk::compile_glsl(shader,true,&error);
 require(!words.empty(),"stream producer shader compilation failed");
 VkShaderModuleCreateInfo mc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
 mc.codeSize=words.size()*4;mc.pCode=words.data();
 vk_check(vkCreateShaderModule(R.device,&mc,nullptr,&o.module),"stream smoke module");
 VkDescriptorSetLayoutBinding binding{0,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_VERTEX_BIT,nullptr};
 VkDescriptorSetLayoutCreateInfo sl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
 sl.bindingCount=1;sl.pBindings=&binding;
 vk_check(vkCreateDescriptorSetLayout(R.device,&sl,nullptr,&o.set),"stream smoke descriptor layout");
 VkPipelineLayoutCreateInfo lc{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
 lc.setLayoutCount=1;lc.pSetLayouts=&o.set;
 vk_check(vkCreatePipelineLayout(R.device,&lc,nullptr,&o.layout),"stream smoke pipeline layout");
 VkPipelineShaderStageCreateInfo vs{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
 vs.stage=VK_SHADER_STAGE_VERTEX_BIT;vs.module=o.module;vs.pName="main";
 VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
 VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
 ia.topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
 VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
 rs.rasterizerDiscardEnable=VK_TRUE;rs.lineWidth=1;
 VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
 VkGraphicsPipelineCreateInfo pc{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
 pc.pNext=&rendering;pc.stageCount=1;pc.pStages=&vs;pc.pVertexInputState=&vi;
 pc.pInputAssemblyState=&ia;pc.pRasterizationState=&rs;pc.layout=o.layout;
 vk_check(vkCreateGraphicsPipelines(R.device,R.pipelineCache,1,&pc,nullptr,&o.pipeline),"stream smoke pipeline");
 auto emit=[&](uint32_t dst) {
    memset(mem::ptr(dst),0,bytes);
    auto storage=stream_scratch(bytes);
    memset(storage.mapped,0,bytes);
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool=R.descriptorPool;ai.descriptorSetCount=1;ai.pSetLayouts=&o.set;
    VkDescriptorSet set{};
    vk_check(vkAllocateDescriptorSets(R.device,&ai,&set),"stream smoke descriptor");
    VkDescriptorBufferInfo bi{storage.buffer,0,bytes};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    write.dstSet=set;write.descriptorCount=1;write.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;write.pBufferInfo=&bi;
    vkUpdateDescriptorSets(R.device,1,&write,0,nullptr);
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};ri.renderArea.extent={1,1};ri.layerCount=1;
    auto cmd=command_buffer();
    vkCmdBeginRendering(cmd,&ri);
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,o.pipeline);
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,o.layout,0,1,&set,0,nullptr);
    vkCmdDraw(cmd,3,1,0,0);
    vkCmdEndRendering(cmd);
    smoke_stream_submit(storage,dst);
 };
 auto tail=[&](uint32_t dst) {
    float value;
    memcpy(&value,mem::ptr(dst)+bytes-4,4);
    return value;
 };
 const bool async=async_stream_enabled();
 const auto start=R.streamResolves,direct=R.streamDirect,waits=R.streamWaits,submits=R.streamSubmissions;
 stream_batch(true);
 for(int i=0;i<6;++i) {
    emit(address);
    UploadSlice input;
    const auto before=R.streamResolves;
    require(stream_vertex(address,bytes,input)==async,"stream prefix forwarding mode");
    if(async) {
        require(tail(address)==0 && R.streamResolves==before,"GPU vertex read forced CPU synchronization");
        UploadSlice sub;
        require(stream_vertex(address+24,bytes-24,sub) && sub.offset==24,"stream aligned subrange");
    } else {
        input=allocate_upload(bytes,4);
        memcpy(input.mapped,mem::ptr(address),bytes);
    }
    triangle(target,nullptr,nullptr,&input);
    require(tail(address)==17.0f,"stream guest writeback missing");
 }
 emit(address);
 UploadSlice partial;
 require(!stream_vertex(address+4,bytes,partial) && tail(address)==17.0f,"partial overlap used stale bytes");
 emit(address);
 resolve_stream_range(address+bytes,1);
 if(async)require(!tail(address),"adjacent range forced a stream wait");
 resolve_stream_range(address+bytes-1,1);
 require(tail(address)==17.0f,"CPU read before producer completed");
 for(int i=0;i<4;++i) {
    auto previous=R.streamResolves;
    for(int n=0;n<3;++n)emit(address+n*65536);
    require(R.streamResolves-previous==(async?1:3),"independent exports failed to batch");
    for(int n=0;n<3;++n)require(tail(address+n*65536)==17.0f,"stream ring reuse lost an export");
 }
 emit(address);
 mem::ptr(address)[5]=0x5a;
 const uint32_t cpuFlush[]={uint32_t(gx2::OP_INVALIDATE)|(3u<<8),0x41,address+5,1};
 gx2::execute(cpuFlush,4);
 float x;
 memcpy(&x,mem::ptr(address),4);
 require(x==-0.8f && mem::ptr(address)[5]==0x5a && tail(address)==17.0f,
         "late stream publication overwrote an explicit CPU flush");
 for(unsigned hard:{0u,1u}) {
    emit(address);
    const uint32_t packet[]={uint32_t(gx2::OP_DRAW_DONE)|(1u<<8),hard};
    gx2::execute(packet,2);
    require(tail(address)==17.0f && !stream_output_pending(),"DrawDone or save drain missed stream exports");
 }
 emit(address);
 stream_batch(false);
 require(tail(address)==17.0f && !stream_output_pending(),"worker batch left guest writes pending");
 emit(address);
 require(tail(address)==17.0f && !stream_output_pending(),"inline stream output did not synchronize");
 require(R.streamSubmissions-submits==25 && R.streamResolves-start==(async?17:25) &&
         R.streamDirect-direct==(async?12:0),"stream submission or forwarding counts changed");
 fprintf(stderr,"[renderer smoke] stream exports=25 direct=%llu batches=%llu fence_waits=%llu, pixels and guest bytes passed\n",
         (unsigned long long)(R.streamDirect-direct),(unsigned long long)(R.streamResolves-start),
         (unsigned long long)(R.streamWaits-waits));
}
void vertex_window_check(Surface& s) {
 struct Resources {
  VkShaderModule vs=VK_NULL_HANDLE,ps=VK_NULL_HANDLE;VkPipelineLayout layout=VK_NULL_HANDLE;VkPipeline pipeline=VK_NULL_HANDLE;
  ~Resources(){if(pipeline)vkDestroyPipeline(R.device,pipeline,nullptr);if(layout)vkDestroyPipelineLayout(R.device,layout,nullptr);if(vs)vkDestroyShaderModule(R.device,vs,nullptr);if(ps)vkDestroyShaderModule(R.device,ps,nullptr);}
 } objects;
 auto module=[&](const char* glsl,bool vertex,VkShaderModule& result) {
  std::string error;auto words=vk::compile_glsl(glsl,vertex,&error);if(words.empty())throw std::runtime_error("smoke GLSL compilation: "+error);
  VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};ci.codeSize=words.size()*4;ci.pCode=words.data();vk_check(vkCreateShaderModule(R.device,&ci,nullptr,&result),"smoke shader module");
 };
 module("#version 450\nlayout(location=0) in vec3 position;layout(location=1) in vec4 tint;layout(location=0) out vec4 vertexColor;void main(){gl_Position=vec4(position.xy,0,1);vertexColor=gl_VertexIndex==int(position.z)?tint:vec4(0,0,1,1);}",true,objects.vs);
 module("#version 450\nlayout(location=0) in vec4 vertexColor;layout(location=0) out vec4 color;void main(){color=vertexColor;}",false,objects.ps);
 VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};vk_check(vkCreatePipelineLayout(R.device,&layout,nullptr,&objects.layout),"smoke pipeline layout");
 VkPipelineShaderStageCreateInfo stages[2]{};
 for(auto& stage:stages){stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;stage.pName="main";}
 stages[0].stage=VK_SHADER_STAGE_VERTEX_BIT;stages[0].module=objects.vs;stages[1].stage=VK_SHADER_STAGE_FRAGMENT_BIT;stages[1].module=objects.ps;
 struct Vertex {float x,y,id,r,g,b,a;};
 VkVertexInputBindingDescription binding{0,sizeof(Vertex),VK_VERTEX_INPUT_RATE_VERTEX};
 VkVertexInputAttributeDescription attributes[2]={{0,0,VK_FORMAT_R32G32B32_SFLOAT,0},{1,0,VK_FORMAT_R32G32B32A32_SFLOAT,12}};
 VkPipelineVertexInputStateCreateInfo vertex{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};vertex.vertexBindingDescriptionCount=1;vertex.pVertexBindingDescriptions=&binding;vertex.vertexAttributeDescriptionCount=2;vertex.pVertexAttributeDescriptions=attributes;
 VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};assembly.topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;assembly.primitiveRestartEnable=VK_TRUE;
 VkViewport viewport{0,0,float(s.extent.width),float(s.extent.height),0,1};VkRect2D scissor{{0,0},{s.extent.width,s.extent.height}};
 VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};vp.viewportCount=vp.scissorCount=1;vp.pViewports=&viewport;vp.pScissors=&scissor;
 VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};raster.polygonMode=VK_POLYGON_MODE_FILL;raster.cullMode=VK_CULL_MODE_NONE;raster.frontFace=VK_FRONT_FACE_COUNTER_CLOCKWISE;raster.lineWidth=1;
 VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};ms.rasterizationSamples=VK_SAMPLE_COUNT_1_BIT;
 VkPipelineColorBlendAttachmentState attachment{};attachment.colorWriteMask=0xf;
 VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};blend.attachmentCount=1;blend.pAttachments=&attachment;
 VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};rendering.colorAttachmentCount=1;rendering.pColorAttachmentFormats=&s.fmt.pixel;
 VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};info.pNext=&rendering;info.stageCount=2;info.pStages=stages;info.pVertexInputState=&vertex;info.pInputAssemblyState=&assembly;info.pViewportState=&vp;info.pRasterizationState=&raster;info.pMultisampleState=&ms;info.pColorBlendState=&blend;info.layout=objects.layout;
 vk_check(vkCreateGraphicsPipelines(R.device,R.pipelineCache,1,&info,nullptr,&objects.pipeline),"smoke triangle pipeline");
 R.pipelineCacheDirty=true;
 R.pipelineCacheChangedFrame=R.frame;
 std::array<Vertex,128> data{};
 for(uint32_t i=100;i<108;++i) {const float xy[3][2]={{-0.8f,-0.8f},{0.8f,-0.8f},{0,0.8f}};data[i]={xy[(i-100)%3][0],xy[(i-100)%3][1],float(i),1,0,0,1};}
 const uint32_t address=0x73510000; // Fixture cache identity; data is supplied directly.
 auto sameSlice=[](const UploadSlice& a,const UploadSlice& b){return a.buffer==b.buffer && a.offset==b.offset;};
 const char* reuseEnv=std::getenv("WWHD_VK_REUSE_VERTEX_SNAPSHOTS");
 const bool reuse=reuseEnv && !std::strcmp(reuseEnv,"1");
 const uint32_t reserved=106*sizeof(Vertex),offset=100*sizeof(Vertex);
 auto original=vertex_window_smoke_snapshot(0,address,reserved,offset,reserved-offset,data.data(),true);
 for(uint32_t i=0;i<offset;++i)require(static_cast<uint8_t*>(original.mapped)[i]==0xCD,"vertex window leading poison missing");
 auto repeated=vertex_window_smoke_snapshot(0,address,reserved,offset,reserved-offset,data.data(),true);
 require(sameSlice(original,repeated)==reuse,"vertex window exact reuse mismatch");
 data[1].r=0.25f;
 auto outside=vertex_window_smoke_snapshot(0,address,reserved,offset,reserved-offset,data.data(),true);
 require(sameSlice(repeated,outside)==reuse,"vertex window outside mutation reuse mismatch");
 data[101].g=0.25f;
 auto changed=vertex_window_smoke_snapshot(0,address,reserved,offset,reserved-offset,data.data(),true);
 require(!sameSlice(outside,changed),"vertex window fetched mutation reused stale slice");
 auto shifted=vertex_window_smoke_snapshot(0,address,reserved,offset+sizeof(Vertex),reserved-offset-sizeof(Vertex),data.data(),true);
 require(!sameSlice(changed,shifted),"vertex window shifted key reused stale slice");
 data[101].g=0;
 auto render=[&](bool window,uint32_t first,int32_t base,bool narrow,bool restart,bool converted) {
  const uint32_t end=restart?first+6:first+3;
  const uint32_t reservation=end*sizeof(Vertex),begin=window?first*sizeof(Vertex):0;
  auto vertices=vertex_window_smoke_snapshot(0,address,reservation,begin,reservation-begin,data.data(),true);
  // A freshly copied slice must preserve every fetched byte, including IDs.
  require(!memcmp(static_cast<uint8_t*>(vertices.mapped)+begin,reinterpret_cast<uint8_t*>(data.data())+begin,reservation-begin),"vertex window snapshot bytes differ");
  std::vector<uint32_t> wide={uint32_t(int64_t(first)-base),uint32_t(int64_t(first+1)-base),uint32_t(int64_t(first+2)-base)};
  if(restart){wide.push_back(UINT32_MAX);for(uint32_t i=3;i<6;++i)wide.push_back(uint32_t(int64_t(first+i)-base));}
  // Custom guest marker and endian conversion are normalized before Vulkan.
  if(converted){
   auto swap=[](uint32_t v){return (v<<24)|((v&0xFF00)<<8)|((v>>8)&0xFF00)|(v>>24);};
   if(restart)wide[3]=0x12345678;
   for(auto& value:wide){const uint32_t guestEndian=swap(value);value=swap(guestEndian);if(restart && value==0x12345678)value=UINT32_MAX;}
  }
  auto indices=allocate_upload(wide.size()*(narrow?2:4),4);
  for(size_t i=0;i<wide.size();++i) {if(narrow){uint16_t value=wide[i]==UINT32_MAX?UINT16_MAX:uint16_t(wide[i]);memcpy(static_cast<uint8_t*>(indices.mapped)+i*2,&value,2);}else memcpy(static_cast<uint8_t*>(indices.mapped)+i*4,&wide[i],4);}
  transition_image(&s,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
  VkRenderingAttachmentInfo target{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};target.imageView=layer_view(&s,0);target.imageLayout=s.layout;target.loadOp=VK_ATTACHMENT_LOAD_OP_CLEAR;target.storeOp=VK_ATTACHMENT_STORE_OP_STORE;target.clearValue.color.float32[3]=1;
  VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};ri.renderArea=scissor;ri.layerCount=1;ri.colorAttachmentCount=1;ri.pColorAttachments=&target;
  auto cmd=command_buffer();vkCmdBeginRendering(cmd,&ri);R.rendering=true;vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,objects.pipeline);
  vkCmdBindVertexBuffers(cmd,0,1,&vertices.buffer,&vertices.offset);vkCmdBindIndexBuffer(cmd,indices.buffer,indices.offset,narrow?VK_INDEX_TYPE_UINT16:VK_INDEX_TYPE_UINT32);
  vkCmdDrawIndexed(cmd,wide.size(),1,0,base,0);end_encoder();mark_gpu_written(&s);flush_async();
 };
 for(int test=0;test<12;++test) {
  const uint32_t first=test>=8?101:100;const int32_t base=test%3==0?-5:test%3==1?5:0;
  const bool narrow=test%2==0,restart=test%4>=2,converted=test%4==3;
  if(test==6)data[101].g=0.5f; // Same key, freshly changed fetched bytes.
  if(test==7)data[1].r=0.3f;   // Never fetched; must not affect pixels.
  render(false,first,base,narrow,restart,converted);auto full=read_image(s,VK_IMAGE_ASPECT_COLOR_BIT,4);
  render(true,first,base,narrow,restart,converted);auto window=read_image(s,VK_IMAGE_ASPECT_COLOR_BIT,4);
  require(full==window,"vertex window/full GPU pixels differ");
  const size_t center=(size_t(s.extent.height/2)*s.extent.width+s.extent.width/2)*4;
  require(window[center]>200 && window[center+2]==0,"vertex window position/VertexIndex invariant failed");
 }
 // More than four queued submissions exercise slot retirement and epoch reset.
 for(int i=0;i<10;++i)render(true,100,i%2?-5:5,i%2,false,false);
 auto final=read_image(s,VK_IMAGE_ASPECT_COLOR_BIT,4);
 require(final[(size_t(s.extent.height/2)*s.extent.width+s.extent.width/2)*4]>200,"vertex window ring retirement failed");
 fprintf(stderr,"[renderer smoke] vertex copy windows/full pixels, poison, signed base, restart, mutation and ring retirement passed\n");
}
void dynamic_uniform_check(Surface& s) {
 if(R.properties.limits.maxDescriptorSetUniformBuffersDynamic<3) {
  fprintf(stderr,"[renderer smoke] dynamic UBO ordering fixture skipped (device limit <3)\n");return;
 }
 struct Resources {
  VkShaderModule vs=VK_NULL_HANDLE,ps=VK_NULL_HANDLE;VkPipelineLayout layout=VK_NULL_HANDLE;VkPipeline pipeline=VK_NULL_HANDLE;
  VkDescriptorSetLayout sets[2]{};
  ~Resources(){for(auto set:sets)if(set)vkDestroyDescriptorSetLayout(R.device,set,nullptr);if(pipeline)vkDestroyPipeline(R.device,pipeline,nullptr);if(layout)vkDestroyPipelineLayout(R.device,layout,nullptr);if(vs)vkDestroyShaderModule(R.device,vs,nullptr);if(ps)vkDestroyShaderModule(R.device,ps,nullptr);}
 } objects;
 auto module=[&](const char* glsl,bool vertex,VkShaderModule& result) {
  std::string error;auto words=vk::compile_glsl(glsl,vertex,&error);if(words.empty())throw std::runtime_error("smoke GLSL compilation: "+error);
  VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};ci.codeSize=words.size()*4;ci.pCode=words.data();vk_check(vkCreateShaderModule(R.device,&ci,nullptr,&result),"smoke shader module");
 };
 module("#version 450\nlayout(set=0,binding=7,std140) uniform Transform{vec4 transform;} ;layout(set=0,binding=1,std140) uniform Tint{vec4 tint;};layout(location=0) out vec4 vcolor;void main(){vec2 p[3]=vec2[3](vec2(-1,-1),vec2(3,-1),vec2(-1,3));gl_Position=vec4(p[gl_VertexIndex]*transform.xy+transform.zw,0,1);vcolor=tint;}",true,objects.vs);
 module("#version 450\nlayout(set=1,binding=3,std140) uniform Factor{vec4 factor;};layout(location=0) in vec4 vcolor;layout(location=0) out vec4 color;void main(){color=vcolor*factor;}",false,objects.ps);
 VkDescriptorSetLayoutBinding vsBindings[2]={{7,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,1,VK_SHADER_STAGE_VERTEX_BIT,nullptr},{1,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,1,VK_SHADER_STAGE_VERTEX_BIT,nullptr}};
 VkDescriptorSetLayoutBinding psBinding{3,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr};
 VkDescriptorSetLayoutCreateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};setInfo.bindingCount=2;setInfo.pBindings=vsBindings;
 vk_check(vkCreateDescriptorSetLayout(R.device,&setInfo,nullptr,&objects.sets[0]),"smoke dynamic VS layout");
 setInfo.bindingCount=1;setInfo.pBindings=&psBinding;vk_check(vkCreateDescriptorSetLayout(R.device,&setInfo,nullptr,&objects.sets[1]),"smoke dynamic PS layout");
 VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};layout.setLayoutCount=2;layout.pSetLayouts=objects.sets;
 vk_check(vkCreatePipelineLayout(R.device,&layout,nullptr,&objects.layout),"smoke dynamic pipeline layout");
 VkPipelineShaderStageCreateInfo stages[2]{};
 for(auto& stage:stages){stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;stage.pName="main";}
 stages[0].stage=VK_SHADER_STAGE_VERTEX_BIT;stages[0].module=objects.vs;stages[1].stage=VK_SHADER_STAGE_FRAGMENT_BIT;stages[1].module=objects.ps;
 VkPipelineVertexInputStateCreateInfo vertex{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
 VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};assembly.topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
 VkViewport viewport{0,0,float(s.extent.width),float(s.extent.height),0,1};VkRect2D scissor{{0,0},{s.extent.width,s.extent.height}};
 VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};vp.viewportCount=vp.scissorCount=1;vp.pViewports=&viewport;vp.pScissors=&scissor;
 VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};raster.polygonMode=VK_POLYGON_MODE_FILL;raster.cullMode=VK_CULL_MODE_NONE;raster.frontFace=VK_FRONT_FACE_COUNTER_CLOCKWISE;raster.lineWidth=1;
 VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};ms.rasterizationSamples=VK_SAMPLE_COUNT_1_BIT;
 VkPipelineColorBlendAttachmentState attachment{};attachment.colorWriteMask=0xf;
 VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};blend.attachmentCount=1;blend.pAttachments=&attachment;
 VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};rendering.colorAttachmentCount=1;rendering.pColorAttachmentFormats=&s.fmt.pixel;
 VkDynamicState dynamicState=VK_DYNAMIC_STATE_SCISSOR;
 VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};dynamic.dynamicStateCount=1;dynamic.pDynamicStates=&dynamicState;
 VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};info.pNext=&rendering;info.stageCount=2;info.pStages=stages;info.pVertexInputState=&vertex;info.pInputAssemblyState=&assembly;info.pViewportState=&vp;info.pRasterizationState=&raster;info.pMultisampleState=&ms;info.pColorBlendState=&blend;info.layout=objects.layout;info.pDynamicState=&dynamic;
 vk_check(vkCreateGraphicsPipelines(R.device,R.pipelineCache,1,&info,nullptr,&objects.pipeline),"smoke triangle pipeline");
 R.pipelineCacheDirty=true;
 R.pipelineCacheChangedFrame=R.frame;
 // Two rounds force a pool reset between freshly allocated descriptor sets.
 for(uint32_t round=0;round<2;++round) {
  uint64_t generation=R.submissionGeneration;
  const float transform[4]={1,1,0,0},factor[4]={1,1,1,1};
  const float tints[2][2][4]={{{1,0,0,1},{0,1,0,1}},{{0,0,1,1},{1,1,0,1}}};
  std::array<UploadSlice,2> transforms{},tintSlices{},factors{};
  for(uint32_t draw=0;draw<2;++draw) {
   // Prepare binding7 before binding1, matching support uniforms prepared last.
   transforms[draw]=allocate_upload(16,R.properties.limits.minUniformBufferOffsetAlignment);
   factors[draw]=allocate_upload(16,R.properties.limits.minUniformBufferOffsetAlignment);
   tintSlices[draw]=allocate_upload(16,R.properties.limits.minUniformBufferOffsetAlignment);
   memcpy(transforms[draw].mapped,transform,16);memcpy(factors[draw].mapped,factor,16);memcpy(tintSlices[draw].mapped,tints[round][draw],16);
  }
  require(transforms[0].buffer==tintSlices[1].buffer&&transforms[0].buffer==factors[1].buffer,"dynamic UBO fixture requires pooled slices");
  VkDescriptorSet sets[2]{};VkDescriptorSetAllocateInfo allocation{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};allocation.descriptorPool=R.descriptorPool;allocation.descriptorSetCount=2;allocation.pSetLayouts=objects.sets;
  vk_check(vkAllocateDescriptorSets(R.device,&allocation,sets),"smoke dynamic descriptor sets");
  VkDescriptorBufferInfo buffers[3]={{transforms[0].buffer,0,16},{tintSlices[0].buffer,0,16},{factors[0].buffer,0,16}};
  VkWriteDescriptorSet writes[3]{};
  for(uint32_t i=0;i<3;++i){writes[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;writes[i].dstSet=sets[i==2?1:0];writes[i].dstBinding=i==0?7:i==1?1:3;writes[i].descriptorCount=1;writes[i].descriptorType=VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;writes[i].pBufferInfo=&buffers[i];}
  vkUpdateDescriptorSets(R.device,3,writes,0,nullptr);
  transition_image(&s,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
  VkRenderingAttachmentInfo target{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};target.imageView=layer_view(&s,0);target.imageLayout=s.layout;target.loadOp=VK_ATTACHMENT_LOAD_OP_CLEAR;target.storeOp=VK_ATTACHMENT_STORE_OP_STORE;
  VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};ri.renderArea=scissor;ri.layerCount=1;ri.colorAttachmentCount=1;ri.pColorAttachments=&target;
  auto cmd=command_buffer();vkCmdBeginRendering(cmd,&ri);R.rendering=true;vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,objects.pipeline);
  for(uint32_t draw=0;draw<2;++draw) {
   // Dynamic offsets are ordered by binding within VS set0, then PS set1.
   uint32_t offsets[3]={uint32_t(tintSlices[draw].offset),uint32_t(transforms[draw].offset),uint32_t(factors[draw].offset)};
   vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,objects.layout,0,2,sets,3,offsets);
   VkRect2D half{{int32_t(draw*s.extent.width/2),0},{s.extent.width/2,s.extent.height}};vkCmdSetScissor(cmd,0,1,&half);vkCmdDraw(cmd,3,1,0,0);
  }
  end_encoder();mark_gpu_written(&s);flush();
  require(R.submissionGeneration!=generation,"dynamic descriptor pool reset did not change generation");
  auto pixels=read_image(s,VK_IMAGE_ASPECT_COLOR_BIT,4);
  for(uint32_t y=0;y<s.extent.height;++y)for(uint32_t x=0;x<s.extent.width;++x)for(uint32_t channel=0;channel<4;++channel)
   require(pixels[(size_t(y)*s.extent.width+x)*4+channel]==uint8_t(tints[round][x<s.extent.width/2?0:1][channel]*255),"dynamic UBO reused-set colors or offset order differ");
 }
 fprintf(stderr,"[renderer smoke] dynamic UBO immutable draws, VS/PS binding order and fresh sets after pool reset passed\n");
}
}
int renderer_smoke_test() {
 try {
  mem::init();
  if (std::getenv("WWHD_SMOKE_SWAPS")) {
      const bool ok=gx2::swap_backpressure_test() && !validation_error_count();
      fprintf(stderr,"[swap smoke] %s\n",ok?"PASS":"FAIL");
      fflush(stderr);
      // The normal render worker is detached and lives until process exit.
      std::_Exit(ok?0:1);
  }
  if (std::getenv("WWHD_SMOKE_SCAN_DUMPS")) { scan_dump_check(); return 0; }
  user_surface_check();
  compact_fetch_layout_check();
  upload_arena_check();asynchronous_submission_check();buffer_cache_check();set_res_scale(1);latch_res_scale();
  {
   stream_seed_smoke_test();
   sampler_smoke_test();
   for (int kind=0;kind<3;++kind) {
     auto& fallback=zero_texture(1,kind==1,kind==2);
     auto bytes=read_image(fallback,fallback.aspect,4);
     require(bytes==std::vector<uint8_t>(4,0),"fallback image must be zeroed");
     require(zero_texture(1,kind==1,kind==2).view==fallback.view,"fallback reuse");
   }
   require(zero_texture(5,false,false).viewType==VK_IMAGE_VIEW_TYPE_2D_ARRAY,"fallback array");
   auto full=stream_scratch(8192), small=stream_scratch(128);
   require(full.buffer==small.buffer && small.size==128 && small.mapped,"stream scratch range");
   reset_feedback_images();
   flush();
   fprintf(stderr,"[renderer smoke] unbound image fallback and stream storage reuse passed\n");
   Image upload(16,16,0x1a,false,2,2);
   upload.s.addr=mem::host_alloc(65536,256);upload.s.mipAddr=mem::host_alloc(65536,256);
   const uint8_t rgba[4]={17,34,51,255};
   for(uint32_t i=0;i<65536;++i){mem::ptr(upload.s.addr)[i]=rgba[i%4];mem::ptr(upload.s.mipAddr)[i]=rgba[i%4];}
   upload_surface(&upload.s);
   uint32_t textureWords[7]={5,0,0,0,(2u<<16)|(1u<<19)|(0u<<22)|(5u<<25),0,0};
   auto swizzled=sampled_texture_view(&upload.s,textureWords);require(swizzled!=VK_NULL_HANDLE&&swizzled==sampled_texture_view(&upload.s,textureWords),"sampled array/swizzle view cache differs");
   auto rgbaWords = std::to_array(textureWords);
   rgbaWords[1] = 0x1au << 26; // RGBA8
   auto linearView = sampled_texture_view(&upload.s,rgbaWords.data());
   rgbaWords[4] |= 1u << 11;   // FORCE_DEGAMMA
   auto srgbView = sampled_texture_view(&upload.s,rgbaWords.data());
   require(linearView != srgbView && srgbView == sampled_texture_view(&upload.s,rgbaWords.data()),
           "RGBA8 linear and sRGB sampling views alias");
   for(uint32_t mip=0;mip<2;++mip)for(uint32_t layer=0;layer<2;++layer)rgba_is(read_image(upload.s,VK_IMAGE_ASPECT_COLOR_BIT,4,mip,layer),rgba,"guest mip/layer upload differs");
   fprintf(stderr,"[renderer smoke] guest upload, two mips and two layers passed\n");
   {
    Image data(16,16,0x1a,false,2,2), dest(32,32,0x1a);
    auto& src=data.s;
    transition_image(&src,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT);
    for(unsigned l=0;l<2;l++)for(unsigned m=0;m<2;m++){
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT,m,1,l,1};
        VkClearColorValue cv{};cv.float32[0]=(10.f+40.f*m+100.f*l)/255.f;cv.float32[3]=1;
        vkCmdClearColorImage(command_buffer(),src.image,src.layout,&cv,1,&range);
    }
    for(unsigned l=0;l<2;l++)for(unsigned m=0;m<2;m++){
        uint32_t words[7]={5,0x1au<<26,0,0,(m<<28)|(1u<<19)|(2u<<22)|(3u<<25),1u|(l<<4)|(1u<<17),0};
        auto red=triangle(dest.s,&src,words);
        fprintf(stderr,"[range] baseMip=%u baseLayer=%u expected=%u sampled=%u\n",m,l,10+40*m+100*l,red);
        require(red==10+40*m+100*l,"subresource mismatch");
    }
   }
   // Use the public surface cache so the public invalidation path sees this fixture.
   SurfaceDesc cacheDesc;
   cacheDesc.addr=upload.s.addr;cacheDesc.mipAddr=upload.s.mipAddr;
   cacheDesc.width=16;cacheDesc.height=16;cacheDesc.pitch=16;cacheDesc.slices=2;
   cacheDesc.mips=2;cacheDesc.format=0x1a;cacheDesc.dim=5;
   auto* cached=find_or_create_surface(cacheDesc,false);
   upload_surface(cached);
   uint64_t checks=g_stat_full_checks,uploads=g_stat_uploads;
   upload_surface(cached);
   require(g_stat_full_checks==checks&&g_stat_uploads==uploads,"same-frame upload bypassed texture cache");
   ++R.frame;
   if(((R.frame+(cached->addr>>12))&63)==0)++R.frame;
   upload_surface(cached);
   require(g_stat_full_checks==checks&&g_stat_uploads==uploads,"unchanged next-frame texture performed a full check");
   const uint8_t changedMip[4]={85,102,119,255};
   for(uint32_t i=0;i<65536;++i)mem::ptr(cached->mipAddr)[i]=changedMip[i%4];
   // The invalidated range starts inside the mip, rather than crossing its base.
   invalidate(2,cached->mipAddr+16,4);
   require(cached->dirty&&cached->lastCheckedFrame!=R.frame,"interior mip invalidation did not reset the upload gate");
   upload_surface(cached);
   require(g_stat_full_checks==checks+1&&g_stat_uploads==uploads+1,"same-frame invalidated mip was not uploaded");
   for(uint32_t layer=0;layer<2;++layer) {
    rgba_is(read_image(*cached,VK_IMAGE_ASPECT_COLOR_BIT,4,0,layer),rgba,"mip invalidation changed the base image");
    rgba_is(read_image(*cached,VK_IMAGE_ASPECT_COLOR_BIT,4,1,layer),changedMip,"invalidated mip guest upload differs");
   }
   {
    auto relocated = cacheDesc;
    relocated.mipAddr=mem::host_alloc(65536,256);
    memset(mem::ptr(relocated.mipAddr),203,65536);
    ++R.frame;
    invalidate(2,relocated.mipAddr,65536);
    auto* moved=find_or_create_surface(relocated,false);
    upload_surface(moved);
    const uint8_t fresh[4]={203,203,203,203};
    rgba_is(read_image(*moved,VK_IMAGE_ASPECT_COLOR_BIT,4,1,0),fresh,"old mip address reused");
    SurfaceDesc d{};
    d.addr=mem::host_alloc(65536,256); d.width=d.pitch=16; d.height=1; d.format=0x1a; d.dim=1;
    auto* two=find_or_create_surface(d,false);
    d.dim=0;
    auto* one=find_or_create_surface(d,false);
    uint32_t words[7]={};
    require(one!=two && sampled_texture_view(one,words),"1D backing image alias");
    d.dim=1; d.height=16; d.addr=mem::host_alloc(65536,256);
    memset(mem::ptr(d.addr),31,65536);
    auto* rt=find_or_create_surface(d,true);
    const float green[4]={0,1,0,1}; const uint8_t greenBytes[4]={0,255,0,255};
    clear_image(*rt,green); flush();
    invalidate(2,d.addr,65536);
    upload_surface(rt);
    rgba_is(read_image(*rt,VK_IMAGE_ASPECT_COLOR_BIT,4),greenBytes,"GPU-only texture invalidation lost pixels");
    memset(mem::ptr(d.addr)+20,72,4);
    invalidate(0x42,d.addr+20,4);
    upload_surface(rt);
    auto mixed=read_image(*rt,VK_IMAGE_ASPECT_COLOR_BIT,4);
    require(mixed[20]==72 && mixed[23]==72 && !memcmp(&mixed[16],greenBytes,4) &&
            !memcmp(&mixed[24],greenBytes,4),"partial CPU update overwrote GPU neighbours");
    mem::ptr(d.addr)[25]=87;
    invalidate(0x42,d.addr+25,1);
    mixed=read_image(*rt,VK_IMAGE_ASPECT_COLOR_BIT,4);
    require(mixed[24]==0 && mixed[25]==87 && mixed[26]==0 && mixed[27]==255 && mixed[23]==72,
            "partial CPU byte update lost other GPU channels");
    auto aliasDesc=d;
    aliasDesc.format=0x41a;
    auto* alias=find_or_create_surface(aliasDesc,true);
    const float blue[4]={0,0,1,1};
    clear_image(*alias,blue);
    memset(mem::ptr(d.addr)+48,91,4);
    invalidate(0x42,d.addr+48,4);
    for(auto* image:{rt,alias}) {
        auto bytes=read_image(*image,VK_IMAGE_ASPECT_COLOR_BIT,4);
        require(bytes[46]==255 && bytes[45]==0 && bytes[48]==91 && bytes[51]==91 &&
                bytes[54]==255,"CPU merge resurrected a stale linear/sRGB alias");
    }
    auto fixture=d;
    std::vector<Surface*> entries;
    for(int i=0;i<32;++i) {
        fixture.addr=mem::host_alloc(4096,256);
        auto* entry=find_or_create_surface(fixture,false);
        upload_surface(entry);
        entries.push_back(entry);
    }
    invalidate(2,entries[11]->addr+12,4);
    for(int i=0;i<32;++i)require(entries[i]->dirty==(i==11),"interval index invalidated the wrong image");
    invalidate(2,moved->mipAddr+8,4);
    require(moved->dirty,"indexed relocated mip was missed");
    R.frame+=4;
    find_or_create_surface(fixture,false);
    require(trim_texture_cache(1,0,3)>0 && entries[0]->evicted && !entries[0]->image &&
            entries.back()->image && rt->image && rt->gpuWritten,"texture budget evicted pinned or GPU data");
    fixture.addr=entries[0]->addr;
    memset(mem::ptr(fixture.addr),77,4096);
    auto* restored=find_or_create_surface(fixture,false);
    require(restored==entries[0] && restored->image && !restored->evicted,"texture restore lost cache identity");
    upload_surface(restored);
    const uint8_t recovered[4]={77,77,77,77};
    rgba_is(read_image(*restored,VK_IMAGE_ASPECT_COLOR_BIT,4),recovered,"restored image used stale guest data");
    ss_reset_surfaces();
    upload_surface(restored);
    invalidate(2,fixture.addr+24,4);
    require(restored->dirty,"stale interval index after snapshot reset");
    fprintf(stderr,"[renderer smoke] indexed invalidation, pinning, eviction and restore passed\n");
    memset(mem::ptr(d.addr),189,65536);
    ++R.frame; invalidate(0x42,d.addr,65536);
    auto* cpu=find_or_create_surface(d,false); upload_surface(cpu);
    const uint8_t replaced[4]={189,189,189,189};
    rgba_is(read_image(*cpu,VK_IMAGE_ASPECT_COLOR_BIT,4),replaced,"CPU replacement hidden by GPU copy");
    set_res_scale(3);latch_res_scale();
    d.addr=mem::host_alloc(65536,256);d.width=d.pitch=64;d.height=36;
    auto* large=find_or_create_surface(d,true);
    require(large->extent.width==192,"expected a 3x render target");
    clear_image(*large,green);
    memset(mem::ptr(d.addr),189,65536);
    invalidate(0x42,d.addr,65536);
    upload_surface(large);
    rgba_is(read_image(*large,VK_IMAGE_ASPECT_COLOR_BIT,4),replaced,"3x CPU upload covered only a corner");
    set_res_scale(1);latch_res_scale();
    fprintf(stderr,"[renderer smoke] relocated mips, dimensions and GPU/CPU ownership passed\n");
   }
   fprintf(stderr,"[renderer smoke] upload cache and interior mip invalidation/readback passed\n");
   {
    // A buffer sampled (with a two-level descriptor) before anything rendered it, then rendered:
    // the render target must be its own one-level surface, not the sampled texture, and later
    // sampling must find the target (issue #47).
    SurfaceDesc t;t.addr=mem::host_alloc(16*16*4,256);t.mipAddr=mem::host_alloc(8*8*4,256);
    t.width=16;t.height=16;t.pitch=16;t.slices=1;t.mips=2;t.format=0x1a;t.dim=1;
    auto* tex=find_or_create_surface(t,false);
    upload_surface(tex);
    SurfaceDesc rt=t;rt.mipAddr=0;rt.mips=1;
    auto* target=find_or_create_surface(rt,true);
    require(target&&target!=tex&&target->mips==1,"render target adopted a sampled mipmapped texture");
    mark_gpu_written(target);
    require(find_or_create_surface(t,false)==target,"sampling after the render did not find the render target");
    fprintf(stderr,"[renderer smoke] render target after a mipmapped sampled texture passed\n");
   }
   {
    // A texel changed in place, unannounced, between the 256 words the former sampled check read
    // (step 1 KiB here): page write tracking must still upload it on the next frame.
    SurfaceDesc bigDesc;bigDesc.addr=mem::host_alloc(256*256*4,256);
    bigDesc.width=256;bigDesc.height=256;bigDesc.pitch=256;bigDesc.slices=1;bigDesc.mips=1;bigDesc.format=0x1a;bigDesc.dim=1;
    for(uint32_t i=0;i<256*256*4;++i)mem::ptr(bigDesc.addr)[i]=rgba[i%4];
    auto* big=find_or_create_surface(bigDesc,false);
    upload_surface(big);
    ++R.frame;
    if(((R.frame+(big->addr>>12))&63)==0)++R.frame;
    upload_surface(big);
    uint64_t bigUploads=g_stat_uploads;
    const uint8_t texel[4]={200,10,20,255};
    memcpy(mem::ptr(bigDesc.addr)+(256+5)*4,texel,4);  // texel (5,1): bytes 1044..1047, not sampled
    ++R.frame;
    if(((R.frame+(big->addr>>12))&63)==0)++R.frame;
    upload_surface(big);
    require(g_stat_uploads==bigUploads+1,"unannounced in-place texel change was not uploaded");
    auto px=read_image(*big,VK_IMAGE_ASPECT_COLOR_BIT,4);
    require(!memcmp(px.data()+(256+5)*4,texel,4)&&!memcmp(px.data(),rgba,4),"unannounced texel change readback differs");
    fprintf(stderr,"[renderer smoke] unannounced in-place texel change between sampled words uploaded next frame\n");
   }
   Image color(16,16,0x1a);const float green[4]={0,1,0,1};const uint8_t greenBytes[4]={0,255,0,255};clear_image(color.s,green);rgba_is(read_image(color.s,VK_IMAGE_ASPECT_COLOR_BIT,4),greenBytes,"color clear differs");
   Image scaled(32,32,0x1a);resample(&color.s,&scaled.s,1);rgba_is(read_image(scaled.s,VK_IMAGE_ASPECT_COLOR_BIT,4),greenBytes,"scaled blit differs");
   // Retire an image while its commands are pending; replacement must not destroy it early.
   clear_image(color.s,green);destroy_surface_image(&color.s);create_surface_image(&color.s,true);const float blue[4]={0,0,1,1};const uint8_t blueBytes[4]={0,0,255,255};clear_image(color.s,blue);rgba_is(read_image(color.s,VK_IMAGE_ASPECT_COLOR_BIT,4),blueBytes,"deferred image replacement differs");
   fprintf(stderr,"[renderer smoke] clear, scaled blit and deferred image replacement passed\n");
   Image depth(16,16,0x11,true);depth.s.addr=mem::host_alloc(65536,256);
   const uint32_t packedDepth=0x5a800000;for(uint32_t i=0;i<65536;i+=4)memcpy(mem::ptr(depth.s.addr)+i,&packedDepth,4);
   upload_surface(&depth.s);
   textureWords[0]=1;require(sampled_texture_view(&depth.s,textureWords)!=VK_NULL_HANDLE,"sampled depth-only view creation failed");
   auto depths=read_image(depth.s,VK_IMAGE_ASPECT_DEPTH_BIT,4);auto stencils=read_image(depth.s,VK_IMAGE_ASPECT_STENCIL_BIT,1);
   for(size_t i=0;i<stencils.size();++i){float value;memcpy(&value,depths.data()+i*4,4);require(std::abs(value-0.5f)<0.00001f&&stencils[i]==0x5a,"depth/stencil guest upload differs");}
   transition_image(&depth.s,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT);
   VkClearDepthStencilValue dv{0.25f,0xa5};VkImageSubresourceRange range{VK_IMAGE_ASPECT_DEPTH_BIT|VK_IMAGE_ASPECT_STENCIL_BIT,0,1,0,1};vkCmdClearDepthStencilImage(command_buffer(),depth.s.image,depth.s.layout,&dv,1,&range);
   depths=read_image(depth.s,VK_IMAGE_ASPECT_DEPTH_BIT,4);stencils=read_image(depth.s,VK_IMAGE_ASPECT_STENCIL_BIT,1);
   for(size_t i=0;i<stencils.size();++i){float value;memcpy(&value,depths.data()+i*4,4);require(value==0.25f&&stencils[i]==0xa5,"depth/stencil clear differs");}
   fprintf(stderr,"[renderer smoke] depth/stencil upload and clear passed\n");
   tiled_overlay_check();
   cpu_overlay_check();
   depth_copy_check();
   volume_target_check();
   Image rendered(64,64,0x1a);stream_forward_check(rendered.s);indexed_stream_check();dynamic_uniform_check(rendered.s);vertex_window_check(rendered.s);triangle(rendered.s);
   if(R.tv.scan)destroy_surface_image(R.tv.scan.get());R.tv.scan=std::make_unique<Surface>();auto& scan=*R.tv.scan;scan.width=64;scan.height=64;scan.format=0x1a;scan.fmt=format_info(scan.format,false);create_surface_image(&scan,false);resample(&rendered.s,&scan,1);mark_gpu_written(&scan);
   auto capturePath=std::filesystem::temp_directory_path()/("wwhd-vulkan-smoke-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".png");
   request_tv_dump(capturePath.string(),0);swap();
   std::ifstream capture(capturePath,std::ios::binary);std::vector<uint8_t> png((std::istreambuf_iterator<char>(capture)),std::istreambuf_iterator<char>());
   const uint8_t signature[8]={137,80,78,71,13,10,26,10};require(png.size()>8&&memcmp(png.data(),signature,8)==0,"PNG capture signature differs");
   auto get32=[&](size_t offset){return (uint32_t(png[offset])<<24)|(uint32_t(png[offset+1])<<16)|(uint32_t(png[offset+2])<<8)|png[offset+3];};
   std::vector<uint8_t> compressed;bool header=false;
   for(size_t offset=8;offset+12<=png.size();) {
    uint32_t size=get32(offset);require(size<=png.size()-offset-12,"PNG capture chunk length differs");
    const uint8_t* type=png.data()+offset+4;const uint8_t* data=type+4;
    require(uint32_t(crc32(0,type,size+4))==get32(offset+8+size),"PNG capture chunk CRC differs");
    if(memcmp(type,"IHDR",4)==0){require(size==13&&get32(offset+8)==64&&get32(offset+12)==64,"PNG capture dimensions differ");header=true;}
    if(memcmp(type,"IDAT",4)==0)compressed.insert(compressed.end(),data,data+size);
    offset+=size+12;
   }
   std::vector<uint8_t> decoded((64*4+1)*64);uLongf decodedSize=decoded.size();require(header&&uncompress(decoded.data(),&decodedSize,compressed.data(),compressed.size())==Z_OK&&decodedSize==decoded.size(),"PNG capture decompression differs");
   size_t pngCenter=32*(64*4+1)+1+32*4;require(decoded[pngCenter]==255&&decoded[pngCenter+1]==0&&decoded[pngCenter+2]==0,"PNG capture triangle center differs");
   fprintf(stderr,"[renderer smoke] queued GPU PNG capture passed: %s\n",capturePath.string().c_str());
   require(R.tv.swapchain!=VK_NULL_HANDLE,"smoke presentation did not create a swapchain");fprintf(stderr,"[renderer smoke] scan-buffer swapchain presentation passed\n");
  }
  // Ensure deferred objects left by readback and stack-owned images are actually reclaimed.
  command_buffer();flush();require(R.garbageBuffers.empty()&&R.garbageImages.empty()&&R.garbageCacheRegions.empty(),"deferred Vulkan resources were not reclaimed");
  require(vk::program_hash_smoke_test(),"guest program mutation or reset left a stale hash");
  save_pipeline_cache();
  require(!validation_error_count(), "Vulkan validation reported errors");
  fprintf(stderr,"[renderer smoke] PASS: actual device upload/clear/blit/depth/triangle/present\n");return 0;
 }catch(const std::exception& e){fprintf(stderr,"[renderer smoke] FAIL: %s\n",e.what());try {command_buffer();flush();}catch(...){}return 1;}
}
} // namespace gfxvk
