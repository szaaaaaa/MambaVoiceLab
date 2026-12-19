// Diagnostic reader for a controlled, unrotated primary display. Never saves pixels.
#include <windows.h>
#include <d3d11.h>
#include <dxgi1_2.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <io.h>
#include <fcntl.h>
#include <cstdio>
#include <chrono>
#include <vector>
using Microsoft::WRL::ComPtr;
using Clock = std::chrono::steady_clock;
static void check(HRESULT r) { if (FAILED(r)) throw r; }
static double elapsed(Clock::time_point t) {
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
static const char shader[] = R"(
Texture2D<float4> source:register(t0);
RWTexture2D<float4> destination:register(u0);
SamplerState bilinear:register(s0);
[numthreads(8,8,1)]
void main(uint3 id:SV_DispatchThreadID) {
    uint w,h; destination.GetDimensions(w,h);
    if(id.x<w && id.y<h) destination[id.xy]=source.SampleLevel(bilinear,(float2(id.xy)+.5)/float2(w,h),0).bgra;
})";
int main() try {
    _setmode(_fileno(stdout),_O_BINARY);
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    ComPtr<IDXGIFactory1> factory;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
    ComPtr<IDXGIAdapter1> adapter;
    ComPtr<IDXGIOutput1> output;
    DXGI_OUTPUT_DESC desc{};
    for(UINT i=0;!output;++i){
        check(factory->EnumAdapters1(i,adapter.ReleaseAndGetAddressOf()));
        for(UINT j=0;;++j){
            ComPtr<IDXGIOutput> candidate;
            if(adapter->EnumOutputs(j,&candidate)==DXGI_ERROR_NOT_FOUND)break;
            check(candidate->GetDesc(&desc));
            if(desc.AttachedToDesktop && !desc.DesktopCoordinates.left && !desc.DesktopCoordinates.top){
                check(candidate.As(&output));break;
            }
        }
    }
    if(desc.Rotation!=DXGI_MODE_ROTATION_IDENTITY)return 2;
    DXGI_ADAPTER_DESC1 adapterInfo{};
    check(adapter->GetDesc1(&adapterInfo));
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> ctx;
    check(D3D11CreateDevice(adapter.Get(),D3D_DRIVER_TYPE_UNKNOWN,nullptr,0,nullptr,0,D3D11_SDK_VERSION,&device,nullptr,&ctx));
    ComPtr<IDXGIOutputDuplication> dup;
    check(output->DuplicateOutput(device.Get(),&dup));
    ComPtr<ID3DBlob> binary,errors;
    check(D3DCompile(shader,sizeof(shader)-1,nullptr,nullptr,nullptr,"main","cs_5_0",0,0,&binary,&errors));
    ComPtr<ID3D11ComputeShader> cs;
    check(device->CreateComputeShader(binary->GetBufferPointer(),binary->GetBufferSize(),nullptr,&cs));
    D3D11_SAMPLER_DESC sd{};
    sd.Filter=D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU=sd.AddressV=sd.AddressW=D3D11_TEXTURE_ADDRESS_CLAMP;
    sd.MaxLOD=D3D11_FLOAT32_MAX;
    ComPtr<ID3D11SamplerState> sampler;
    check(device->CreateSamplerState(&sd,&sampler));
    ctx->CSSetShader(cs.Get(),nullptr,0);
    ctx->CSSetSamplers(0,1,sampler.GetAddressOf());
    ComPtr<ID3D11Texture2D> source,scaledTexture,staging[2];
    ComPtr<ID3D11ShaderResourceView> srv;
    ComPtr<ID3D11UnorderedAccessView> uav;
    D3D11_TEXTURE2D_DESC d{};
    std::vector<unsigned char> bytes;
    int op;
    while((op=getchar())!=EOF){
        if(op!='F' && op!='G')return 3;
        auto t=Clock::now();
        DXGI_OUTDUPL_FRAME_INFO info{};
        ComPtr<IDXGIResource> frame;
        HRESULT r=dup->AcquireNextFrame(60,&info,&frame);
        if(r==DXGI_ERROR_WAIT_TIMEOUT){printf("{\"timeout\":true}\n");fflush(stdout);continue;}
        check(r);
        const double acquire=elapsed(t);
        ComPtr<ID3D11Texture2D> tex;
        check(frame.As(&tex));
        if(!source){
            tex->GetDesc(&d);
            if(d.Format!=DXGI_FORMAT_B8G8R8A8_UNORM)return 4;
            d.MiscFlags=0;d.BindFlags=D3D11_BIND_SHADER_RESOURCE;
            check(device->CreateTexture2D(&d,nullptr,&source));
            check(device->CreateShaderResourceView(source.Get(),nullptr,&srv));
            auto reduced=d;
            const double scale=min(960.0/d.Width,540.0/d.Height);
            reduced.Width=UINT(d.Width*scale+.5);reduced.Height=UINT(d.Height*scale+.5);
            reduced.Format=DXGI_FORMAT_R8G8B8A8_UNORM;
            reduced.BindFlags=D3D11_BIND_UNORDERED_ACCESS;
            check(device->CreateTexture2D(&reduced,nullptr,&scaledTexture));
            check(device->CreateUnorderedAccessView(scaledTexture.Get(),nullptr,&uav));
            for(int i=0;i<2;i++){
                auto stage=i?reduced:d;
                stage.Usage=D3D11_USAGE_STAGING;stage.BindFlags=0;stage.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
                check(device->CreateTexture2D(&stage,nullptr,&staging[i]));
            }
        }
        // Always refresh the full texture. Skipped frames and separate cursors cannot be inferred from dirty rectangles.
        ctx->CopyResource(source.Get(),tex.Get());
        check(dup->ReleaseFrame());
        const bool gpu=op=='G';
        D3D11_TEXTURE2D_DESC out{};
        staging[gpu]->GetDesc(&out);
        if(gpu){
            ctx->CSSetShaderResources(0,1,srv.GetAddressOf());
            ctx->CSSetUnorderedAccessViews(0,1,uav.GetAddressOf(),nullptr);
            ctx->Dispatch((out.Width+7)/8,(out.Height+7)/8,1);
            ID3D11ShaderResourceView* noSrv=nullptr;
            ID3D11UnorderedAccessView* noUav=nullptr;
            ctx->CSSetShaderResources(0,1,&noSrv);
            ctx->CSSetUnorderedAccessViews(0,1,&noUav,nullptr);
        }
        ctx->CopyResource(staging[gpu].Get(),gpu?scaledTexture.Get():source.Get());
        D3D11_MAPPED_SUBRESOURCE map{};
        auto wait=Clock::now();
        check(ctx->Map(staging[gpu].Get(),0,D3D11_MAP_READ,0,&map));
        const double sync=elapsed(wait);
        const UINT stride=out.Width*4;
        bytes.resize(stride*out.Height);
        for(UINT y=0;y<out.Height;y++)memcpy(bytes.data()+stride*y,(BYTE*)map.pData+map.RowPitch*y,stride);
        ctx->Unmap(staging[gpu].Get(),0);
        printf("{\"width\":%u,\"height\":%u,\"vendor\":%u,\"acquireMs\":%.3f,\"mapMs\":%.3f,\"nativeMs\":%.3f,\"accumulated\":%u,\"cursor\":%d}\n",
               out.Width,out.Height,adapterInfo.VendorId,acquire,sync,elapsed(t),info.AccumulatedFrames,info.PointerPosition.Visible);
        if(fwrite(bytes.data(),1,bytes.size(),stdout)!=bytes.size())break;
        fflush(stdout);
    }
    return 0;
} catch(HRESULT hr) {fprintf(stderr,"DXGI %08lx\n",hr);return 1;}
