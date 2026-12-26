#include <undercrank/generate.hpp>
#include <undercrank/video.hpp>
#include <undercrank/memory.hpp>
#include "../src/allocate.hpp"
#include "../src/routing.hpp"
#include "../src/prefetch.hpp"
#include "../src/staging.hpp"
#include "../src/video_rgb.hpp"
#include <undercrank/layout.hpp>
#include <array>
#include <undercrank/schedule.hpp>
#include <undercrank/weights.hpp>
#include <cmath>
#include <fstream>
#include <iostream>
#include <unistd.h>

using namespace undercrank;
void expect(bool ok) {
    if (!ok) throw std::runtime_error("test expectation failed");
}
template<typename F> void reject(F f) {
    try { f(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("invalid input accepted");
}

struct Fixture {
    char path[64] = "/tmp/uc-test-XXXXXX";
    Fixture() {
        int fd = mkstemp(path);
        if (fd < 0) throw std::runtime_error("mkstemp failed");
        close(fd);
    }
    ~Fixture() { unlink(path); }
    void save(std::string header, std::string payload) {
        std::ofstream file(path, std::ios::binary);
        std::uint64_t n = header.size();
        file.write(reinterpret_cast<const char*>(&n), 8);
        file << header << payload;
        if (!file) throw std::runtime_error("test file write failed");
    }
};

void check_shards() {
    namespace fs = std::filesystem;
    char temp[]="/tmp/uc-index-XXXXXX";
    if (!mkdtemp(temp)) throw std::runtime_error("mkdtemp failed");
    fs::path dir(temp);
    struct Cleanup {
        fs::path dir;
        ~Cleanup() { std::error_code ec; fs::remove_all(dir,ec); }
    } cleanup{dir};
    Fixture a,b;
    a.save(R"({"model.language_model.layers.0.x":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}})","AB");
    b.save(R"({"model.visual.y":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}})","CD");
    fs::create_hard_link(a.path,dir/"a.safetensors");
    auto index=dir/"model.safetensors.index.json";
    std::ofstream(index) << R"({"weight_map":{"model.language_model.layers.0.x":"a.safetensors","model.visual.y":"b.safetensors"}})";
    reject([&]{ Checkpoint ck(dir); });
    fs::create_hard_link(b.path,dir/"b.safetensors");
    {
        Checkpoint ck(dir);
        expect(ck.original_text() && !ck.original_dit());
        expect(ck.at("model.layers.0.x").data[0]==std::byte{'A'});
        expect(ck.at("visual.y").data[1]==std::byte{'D'});
    }
    std::ofstream(index) << R"({"weight_map":{"model.visual.y":"a.safetensors"}})";
    reject([&]{ Checkpoint ck(dir); });
    std::ofstream(index) << R"({"weight_map":{"model.visual.y":"b.safetensors","missing":"b.safetensors"}})";
    reject([&]{ Checkpoint ck(dir); });
    std::ofstream(index) << R"({"weight_map":{"x":"../a.safetensors"}})";
    reject([&]{ Checkpoint ck(dir); });
    fs::remove(index);
    a.save(R"({"transformer_blocks.0.ff.net.0.proj.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}})","AB");
    std::ofstream(dir/"diffusion_pytorch_model.safetensors.index.json")
        << R"({"weight_map":{"transformer_blocks.0.ff.net.0.proj.weight":"a.safetensors"}})";
    Checkpoint ck(dir);
    expect(ck.original_dit() && ck.at("blocks.0.mlp.fc1.weight").data.size()==2);
    reject([&]{ ck.validate_h3(); });
}

void check_int8() {
    Fixture file;
    auto read=[&](std::string config, bool scalar) {
        int end=512+(scalar?4:8);
        std::string header=R"({"x.weight":{"dtype":"I8","shape":[2,256],"data_offsets":[0,512]},)"
            R"("x.weight_scale":{"dtype":"F32","shape":)" + std::string(scalar?"[]":"[2,1]") +
            R"(,"data_offsets":[512,)" + std::to_string(end) + R"(]},"x.comfy_quant":{"dtype":"U8","shape":[)" +
            std::to_string(config.size()) + R"(],"data_offsets":[)" + std::to_string(end) + "," +
            std::to_string(end+config.size()) + "]}}";
        file.save(header,std::string(end,'x')+config);
        return Checkpoint(file.path).at("x.weight").quant;
    };
    std::string row=R"({"format":"int8_tensorwise","convrot":false,"per_row":true})";
    std::string tensor=R"({"format":"int8_tensorwise"})";
    std::string rotated=R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})";
    expect(read(row,false)==Quant::int8_row);
    expect(read(tensor,true)==Quant::int8_tensor);
    expect(read(rotated,false)==Quant::int8_convrot);
    reject([&]{ read(row,true); });
    reject([&]{ read(tensor,false); });
    reject([&]{ read(rotated,true); });
    reject([&]{ read(R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64})",false); });
}

int main() try {
    {
        Request r{};
        r.frames=22; r.width=r.height=128;
        for (Mode m:{Mode{},Mode(3)}) {
            r.denoise.mode=m;
            try {
                generate(Models{},r,[](Stage,int,int)->bool {throw std::logic_error("unexpected progress");});
                throw std::runtime_error("missing or unknown mode accepted");
            } catch (const std::invalid_argument& e) {
                expect(std::string_view(e.what()).find("mode")!=std::string_view::npos);
            }
        }
        for (auto mode:{Mode::quality,Mode::fast}) {
            r.denoise.mode=mode;
            for (auto setting:{Toggle::automatic,Toggle::off,Toggle::on}) {
                r.bf16_video=setting;
                bool reduced=setting==Toggle::on || (setting==Toggle::automatic &&
                             mode==Mode::fast);
                if (mode==Mode::fast && setting==Toggle::off) {
                    reject([&]{detail::decoder_options(r,false);});
                    reject([&]{detail::decoder_options(r,true);});
                    continue;
                }
                auto standard=detail::decoder_options(r,false);
                expect(standard.cudnn==(mode==Mode::fast));
                expect(standard.reduced==reduced && standard.gpu_rgb==reduced);
                expect(standard.fp8_ffn==(reduced && mode==Mode::fast));
                if (setting==Toggle::off) reject([&]{detail::decoder_options(r,true);});
                else {
                    auto crisp=detail::decoder_options(r,true);
                    expect(crisp.reduced && !crisp.gpu_rgb && crisp.fp8_ffn==(mode==Mode::fast));
                }
            }
        }
        r.bf16_video=Toggle::automatic;
        r.denoise.mode=Mode::fast;
        r.fp8_video_ffn=Toggle::off;
        expect(!detail::decoder_options(r,false).fp8_ffn);
        r.fp8_video_ffn=Toggle::automatic;
        r.video_fusion=Toggle::off;
        reject([&]{detail::decoder_options(r,false);});
        r.video_fusion=Toggle::automatic;
        r.denoise.mode=Mode::quality;
        r.fp8_video_ffn=Toggle::on;
        expect(detail::decoder_options(r,false).gpu_rgb && detail::decoder_options(r,true).reduced);
        r.video_fusion=Toggle::off;
        reject([&]{detail::decoder_options(r,false);});
        r.video_fusion=Toggle::on;
        expect(detail::decoder_options(r,false).gpu_rgb);
        r.video_fusion=Toggle::automatic;
        r.fp8_video_ffn=Toggle::off;
        r.video_attention=Attention::cudnn;
        r.video_fusion=Toggle::off;
        reject([&]{detail::decoder_options(r,true);});
        reject([&]{detail::decoder_options(r,false);});
        r.video_fusion=Toggle::automatic;
        expect(detail::decoder_options(r,false).gpu_rgb);
        r.video_attention=Attention::sage;
        reject([&]{detail::decoder_options(r,false);});
    }
    {
        DenoiseOptions o;
        auto select=[&]{return detail::routing(o,true,true,false,true);};
        auto check_schedule=[&] {
            for (auto steps:{1,2,3,4,6,8,12,36}) {
                o.steps=steps;
                o.mode=Mode::quality;
                expect(!select().active() && select().middle_tau==0);
                expect(detail::denoiser_attention(o)==Attention::cudnn);
                o.mode=Mode::fast;
                expect(detail::denoiser_attention(o)==Attention::sage);
                const auto route=select();
                expect(route.active()==(steps>=2) && o.first_sparse_step()==2);
                expect(route.tau==(steps>=2 ? 1.3f : 0.f) && route.keep==0);
                expect(route.middle_tau==(steps>=4 ? 1.5f : 0.f));
                for (int i=1;i<=steps;++i) expect(route.middle_step(i)==(i>=4 && i<=7));
            }
        };
        check_schedule();
        o.video_shift=6;
        o.adapters.push_back({"turbo",AdapterKind::ref_turbo_v11});
        check_schedule();
        o.audio_shift=4; o.condition_time=.8f;
        o.adapters[0].strength=.5f;
        o.adapters.push_back({"style",AdapterKind::ordinary});
        check_schedule();
        o.adapters.erase(o.adapters.begin());
        o.integrated_turbo=true;
        check_schedule();
        o.steps=1; o.sparse_tau=1.2f;
        reject([&]{detail::denoiser_attention(o);});
        o.sparse_start_step=1;
        expect(select().tau==1.2f);
        o.sparse_tau=0;
        o.steps=8;
        o.sparse_start_step=8; expect(select().middle_tau==0); o.sparse_start_step=0;
        o.sparse_middle_tau=0; expect(select().middle_tau==0);
        o.sparse_middle_tau.reset();
        o.sparse_tau=1.1f; expect(select().tau==1.1f && select().middle_tau==0); o.sparse_tau=0;
        o.sparse_keep_percent=20; expect(select().keep==20 && select().middle_tau==0); o.sparse_keep_percent=0;
        o.fast_sparse=false; expect(!select().active() && select().middle_tau==0); o.fast_sparse=true;
        o.sparse_middle_tau=1.6f;
        expect(select().tau==1.3f && select().middle_tau==1.6f);
        o.steps=3; reject(select); o.steps=8;
        o.fast_sparse=false; reject(select); o.fast_sparse=true;
        reject([&]{detail::routing(o,false,true,false,true);});
        o.sparse_middle_tau=-1; reject(select);
        o.sparse_middle_tau=std::numeric_limits<float>::quiet_NaN(); reject(select);
        o.sparse_middle_tau.reset();
        o.sparse_start_step=1; expect(select().active());
        o.sparse_start_step=4; expect(select().active());
        o.sparse_start_step=9; reject(select);
        o.sparse_start_step=0;
        reject([&]{detail::routing(o,false,true,false,true);});
        reject([&]{detail::routing(o,true,false,false,true);});
        reject([&]{detail::routing(o,true,true,true,true);});
        reject([&]{detail::routing(o,true,true,false,false);});
        o.attention=Attention::sage; expect(select().active());
        o.attention=Attention::native; reject(select);
        o.fast_sparse=false; expect(detail::denoiser_attention(o)==Attention::native);
        o.fast_sparse=true; o.attention=Attention::automatic;
        o.sparse_summaries=false;
        for (auto mode:{Mode::quality,Mode::fast}) {
            o.mode=mode;
            o.sparse_tau=1.3f;
            expect(select().tau==1.3f && o.first_sparse_step()==2);
            o.steps=2; expect(select().active()); o.steps=8;
            o.attention=Attention::cudnn; reject(select); o.attention=Attention::automatic;
            o.fusion=Toggle::off; reject(select); o.fusion=Toggle::automatic;
            reject([&]{detail::routing(o,false,true,false,true);});
            o.sparse_keep_percent=20; reject(select);
            o.sparse_tau=0; expect(select().keep==20);
            o.sparse_start_step=3; expect(select().keep==20);
            o.sparse_middle_tau=1.5f; reject(select);
            o.sparse_start_step=0; o.sparse_keep_percent=0; o.sparse_middle_tau.reset();
        }
    }
    check_int8();
    check_shards();
    {
        // Unaligned data offset, a partial final page, and multiple read-ahead windows.
        Fixture f;
        f.save(R"({"tensor":{"dtype":"BF16","shape":[1048577],"data_offsets":[0,2097154]}})",
               std::string(2097154,'a'));
        Checkpoint file(f.path);
        auto& t=file.at("tensor");
        expect(detail::advise_pages(t)==t.data.size());
        expect(t.data.front()==std::byte{'a'} && t.data.back()==std::byte{'a'});
        expect(detail::advise_pages(TensorView{})==0);
        std::vector<std::byte> dst(t.data.size()+1);
        detail::ParallelCopy copy;
        for (auto count:{t.data.size(),t.data.size()-1,std::size_t(3)}) {
            std::fill(dst.begin(),dst.end(),std::byte{0});
            copy.run(dst.data(),t.data.data(),count);
            expect(std::equal(dst.begin(),dst.begin()+count,t.data.begin()));
            expect(dst[count]==std::byte{0});
        }
    }
    // Placement follows the live memory budget independently of the sampler.
    {
        DenoiseOptions o;
        expect(o.max_device_blocks==0);
        o.reserve_bytes=30;
        auto plan=[&](std::size_t free,std::span<const std::size_t> prefix={},
                      bool original=false,bool observing=false) {
            return detail::plan_stack(o,free,100,prefix,original,observing);
        };
        for (auto mode:{Mode::quality,Mode::fast}) {
            o.mode=mode;
            for (std::size_t n=1;n<=50;++n) {
                const auto p=plan(30+n*100+99);
                const auto slots=n==50 ? 0u : n==1 ? 1u : 2u;
                expect(p.layers.slots==slots && p.layers.resident==n-slots);
                expect(p.layers.streamed==50-p.layers.resident && p.layers.peak==n*100);
                expect(p.graphs==(n==50) && p.pipeline==(n==50));
            }
        }
        reject([&]{plan(129);});
        reject([&]{plan(29);});
        expect(plan(SIZE_MAX).layers.resident==50);
        expect(!plan(5030,{},true).graphs && !plan(5030,{},false,true).pipeline);
        o.steps=2; expect(!plan(5030).graphs);
        o.steps=8;
        o.graphs=Toggle::on;
        reject([&]{plan(5029);});
        reject([&]{plan(5030,{},true);});
        reject([&]{plan(5030,{},false,true);});
        expect(plan(5030).graphs && !plan(5030).pipeline);
        o.graphs=Toggle::automatic;
        o.prefetch=Toggle::on;
        reject([&]{plan(130);});
        o.prefetch=Toggle::off;
        expect(plan(830).layers.resident==7 && !plan(5030).pipeline);
        o.prefetch=Toggle::automatic;
        o.max_device_blocks=50;
        reject([&]{plan(5029);});
        o.max_device_blocks=8;
        expect(plan(5030).layers.resident==6);
        reject([&]{plan(829);});
        o.graphs=Toggle::on;
        reject([&]{plan(5030);});
        o.graphs=Toggle::automatic;
        o.max_device_blocks=0;
        std::array<std::size_t,50> prefix;
        prefix.fill(90);
        const auto warm=plan(30,prefix);
        expect(warm.cached==50 && warm.graphs && !warm.pipeline);
        const auto partial=plan(430,std::span(prefix).first(46));
        expect(partial.cached==46 && partial.pipeline && partial.graphs);
        expect(plan(429,std::span(prefix).first(46)).layers.resident==47);
        // The reserve can reclaim a suffix of an old cache before allocation.
        o.reserve_bytes=181;
        const auto smaller=plan(0,prefix);
        expect(smaller.cached==47 && smaller.layers.resident==45 && !smaller.graphs);
        o.reserve_bytes=30;
        o.max_device_blocks=8;
        expect(plan(30,prefix).cached==8);
        o.max_device_blocks=0;
        int loads=0,pins=0;
        detail::allocate_stack(partial,[&](auto i){expect(i==46u+loads++);},[&]{++pins;});
        expect(loads==4 && pins==1);
        detail::allocate_stack(warm,[&](auto){++loads;},[&]{++pins;});
        expect(loads==4 && pins==1);
        // Inject failures without exhausting the device. Never shrink or retry.
        for (const auto& p:{plan(830),plan(5030)}) {
            pins=loads=0;
            reject([&]{detail::allocate_stack(p,[&](auto){++loads;},[&]{
                ++pins; throw AllocationFailure(true,100);
            });});
            expect(pins==1 && loads==0);
            pins=0;
            reject([&]{detail::allocate_stack(p,[&](auto i){
                ++loads; if(i==3) throw AllocationFailure(false,100);
            },[&]{++pins;});});
            expect(pins==1 && loads==4);
        }
    }
    Geometry target{2,4,6,4};
    std::array tags{1,0,1};
    auto layout = pack(target,tags);
    expect(layout.rows()==23 && layout.audio[4]==7 && layout.video.front()==11);
    expect(layout.tags[1]==0 && layout.positions[7].w==layout.positions[13].w);
    expect(std::abs(layout.positions[17].t-(3+5.f/3))<1e-6);
    Reference begin{ReferenceKind::first,{1,4,6,0}}, end{ReferenceKind::last,{1,4,6,0}};
    auto lead=pack(target,tags,std::array{begin});
    auto tail=pack(target,tags,std::array{end});
    expect(lead.fixed_video==6 && tail.fixed_video==6 && lead.positions[3].t==3);
    expect(std::abs(tail.positions[3].t-29.f/3)<1.e-6 && tail.audio==lead.audio);
    auto fl = pack(target,tags,std::array{begin,end});
    expect(fl.fixed_video==12 && fl.fixed_audio==0 && fl.audio[0]==15);
    expect(fl.positions[3].t==fl.positions[23].t && std::abs(fl.positions[9].t-29.f/3)<1.e-6);
    Reference image{ReferenceKind::image,{1,2,2,0}};
    Reference sound{ReferenceKind::audio,{0,0,0,2}};
    Reference clip{ReferenceKind::video,{1,2,4,3}};
    auto ref = pack(target,tags,std::array{image,sound,clip});
    expect(ref.fixed_video==3 && ref.fixed_audio==10 && ref.video[1]==14 && ref.audio[0]==4);
    expect(ref.positions[8].t==6 && ref.positions[14].t==6 && ref.positions[16].t==9);
    reject([&]{ pack(target,tags,std::array{end,begin}); });
    reject([&]{ pack(target,tags,std::array{image,begin}); });
    reject([&]{ pack({2,4,7,4},tags); });
    reject([&]{ pack({1000000,2000000,2000000,1},tags); });
    reject([&]{ pack(target,std::array{2}); });
    expect(decoded_frames(1)==1 && decoded_frames(5)==17 && decoded_frames(7)==22);
    expect(decoded_frames(12)==39 && decoded_frames(52)==175);
    {
        struct Layer { std::size_t bytes() const {return 100;} };
        std::vector<Layer> layers(8);
        detail::make_room(layers,300,300);
        expect(layers.size()==8);
        detail::make_room(layers,300,401);
        expect(layers.size()==6);
        detail::make_room(layers,0,900);
        expect(layers.empty());
        Fixture f;
        const VideoGrid grid{102,84,48};
        // 345 frames at 768 x 1344 need 2,527,451,136 BF16 QKV elements.
        expect(detail::crisp_backbone_bytes(grid)==411369ull*5*2048*2);
        expect(detail::crisp_backbone_bytes({102,48,84})==detail::crisp_backbone_bytes(grid));
        expect(detail::crisp_backbone_bytes({1024,128,64})==(8388608ull+1025)*5*2048*2);
        reject([]{detail::crisp_backbone_bytes({1025,1,1});});
        reject([]{detail::crisp_backbone_bytes({7,0,1});});
        reject([]{detail::crisp_backbone_bytes({7,513,1});});
        try {
            decode_crisp({}, {},grid,{});
            throw std::runtime_error("empty CrispVAE input accepted");
        } catch (const std::invalid_argument& e) {
            expect(std::string_view(e.what()).find("9870336 latent values")!=std::string_view::npos);
        }
        Models models;
        models.crisp_vae=f.path;
        Request r{};
        r.frames=22; r.height=2048; r.width=1056;
        for (Mode mode:{Mode::quality,Mode::fast}) {
            r.denoise.mode=mode;
            try {
                generate(models,r,[](Stage,int,int)->bool {throw std::logic_error("late grid check");});
                throw std::runtime_error("oversized CrispVAE frame accepted");
            } catch (const std::invalid_argument& e) {
                expect(std::string_view(e.what()).find("CrispVAE latent grid 7x128x66")!=std::string_view::npos);
            }
        }
        const auto fp32=detail::video_decode_bytes(f.path,grid,false,false,false,false);
        const auto bf16=detail::video_decode_bytes(f.path,grid,true,true,true,false);
        const auto fp8=detail::video_decode_bytes(f.path,grid,true,true,true,true);
        expect(fp32>bf16 && bf16>fp8 && fp8>detail::rgb_workspace_bytes(grid));
        expect(detail::crisp_decode_bytes(f.path,grid)>detail::crisp_decode_bytes(f.path,{7,8,8}));
    }
    expect(detail::rgb_workspace_bytes({102,84,48})==174268416);
    expect(detail::rgb_workspace_bytes({7,16,16})==128u*1024*1024);
    reject([]{detail::rgb_workspace_bytes({102,84,48},{16,16});});
    reject([]{ decoded_frames(0); });
    auto full_grid=geometry(175,576,1024);
    expect(full_grid.frames==52 && full_grid.audio==292 && full_grid.width==64 && full_grid.height==36);
    reject([]{ geometry(175,575,1024); });
    reject([]{ geometry(174,576,1024); });
    Fixture file;
    std::string x = R"("x":{"dtype":"U8","shape":[2],"data_offsets":[0,2]})";
    file.save("{" + x + "}", "AB");
    {
        Checkpoint ck(file.path);
        expect(ck.at("x").data.size() == 2 && ck.at("x").data[1] == std::byte{'B'});
        reject([&]{ ck.validate_pruned_h3(); });
    }
    auto bad = [&](std::string header, std::string payload) {
        file.save(header, payload);
        reject([&]{ Checkpoint ck(file.path); });
    };
    bad("{" + x + "," + x + "}", "AB");
    bad("{" + x + "}", "A");
    bad("{" + x + "}", "ABX");
    bad("{" + x + R"(,"y":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})", "AB");
    bad(R"({"w":{"dtype":"F32","shape":[4611686018427387904],"data_offsets":[0,0]}})", "");
    bad(R"({"w":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}})", "AB");
    bad(R"({"u.weight":{"dtype":"I8","shape":[1,2],"data_offsets":[0,2]}})", "AB");
    auto full = plan_residency({100,10,10,20,10,6}, true);
    expect(full.slots == 0 && full.resident == 6 && full.peak == 90);
    auto partial = plan_residency({99,10,10,20,10,6}, true);
    expect(partial.slots == 2 && partial.resident == 3 && partial.streamed == 3 && partial.peak == 80);
    reject([]{ (void)plan_residency({50,10,10,20,10,6}, true); });
    auto one = plan_residency({50,10,10,20,10,6}, false);
    expect(one.slots == 1 && one.resident == 0 && one.streamed == 6);
    reject([]{ (void)plan_residency({49,10,10,20,10,6}, false); });
    reject([]{ (void)plan_residency({SIZE_MAX,1,SIZE_MAX,0,10,6}, false); });
    for (auto shift : {3.f, 6.f, 12.f}) {
        for (auto n : {1u, 4u, 8u, 24u, 36u, 49u}) {
            auto steps = schedule(n, shift);
            expect(steps.size() == n && steps.front().time() == 0.f && steps.back().next == 0.f);
            for (unsigned i = 0; i < n; ++i) {
                double b = double(n - i) / n;
                expect(std::abs(steps[i].sigma - shift*b/(1+(shift-1)*b)) < 2e-7);
            }
        }
    }
    reject([]{ schedule(0, 3); });
    reject([]{ schedule(8, NAN); });
    std::cout << "checkpoint, residency and Euler grid checks passed\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
