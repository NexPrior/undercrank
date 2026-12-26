#include <undercrank/undercrank.h>
#include <undercrank/generate.hpp>
#include <nlohmann/json.hpp>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <csignal>
#include <fstream>
#include <iostream>

namespace {
using Json=nlohmann::json;
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
volatile std::sig_atomic_t stop=0;
void interrupt(int){stop=1;}
void fields(const Json& item,std::initializer_list<std::string_view> allowed) {
    if (!item.is_object()) throw std::invalid_argument("expected an object");
    for (auto& [key,value]:item.items())
        if (std::find(allowed.begin(),allowed.end(),key)==allowed.end())
            throw std::invalid_argument("unknown key: "+key);
}
const char* string(const Json& obj,const char* key) {
    auto& value=obj.at(key).get_ref<const std::string&>();
    if (value.find('\0')!=std::string::npos) throw std::invalid_argument("embedded NUL in input");
    return value.c_str();
}
uint64_t integer(const Json& obj,const char* key,uint64_t maximum=INT32_MAX) {
    auto& value=obj.at(key);
    if (!value.is_number_unsigned() || value.get<uint64_t>()>maximum)
        throw std::invalid_argument(std::string("bad unsigned integer: ")+key);
    return value.get<uint64_t>();
}
template<class E>
E option(const Json& obj,const char* key,E fallback,std::initializer_list<std::string_view> names) {
    if (!obj.contains(key)) return fallback;
    auto& value=obj.at(key).get_ref<const std::string&>();
    auto p=std::find(names.begin(),names.end(),value);
    if (p==names.end()) throw std::invalid_argument(std::string("unsupported ")+key+": "+value);
    return E(p-names.begin());
}
template<class T>
std::vector<T> read(const fs::path& path,std::size_t limit,bool exact) {
    auto n=fs::file_size(path);
    if (!n || n%sizeof(T) || n/sizeof(T)>limit || (exact && n/sizeof(T)!=limit))
        throw std::invalid_argument("bad raw input size: "+path.string());
    std::vector<T> data(n/sizeof(T));
    std::ifstream file(path,std::ios::binary);
    if (!file.read(reinterpret_cast<char*>(data.data()),n)) throw std::runtime_error("raw input read failed");
    return data;
}
void write(const fs::path& path,const void* data,std::size_t bytes) {
    std::ofstream file(path,std::ios::binary);
    file.write(reinterpret_cast<const char*>(data),bytes);
    file.close();
    if (!file) throw std::runtime_error("output write failed: "+path.string());
}
double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}
int report(void* user,uc_stage stage,int step,int total) {
    constexpr const char* labels[]={"text","noise","denoise","video","audio","complete"};
    std::fprintf(stderr,"%s step=%d/%d elapsed_s=%.4f\n",labels[stage],step,total,
                 seconds(*static_cast<Clock::time_point*>(user)));
    return !stop;
}
}

int generate_command(const char* input,const char* output) {
    static_assert(std::endian::native==std::endian::little && sizeof(float)==4);
    fs::path directory(output);
    if (fs::exists(directory)) throw std::runtime_error("output directory already exists");
    auto begin=Clock::now();
    std::ifstream file(input);
    if (!file) throw std::runtime_error("cannot open request file");
    Json obj=Json::parse(file);
    fields(obj,{"models","prompt","frames","height","width","seed","steps","video_shift","audio_shift",
        "sparse_keep_percent","sparse_tau","sparse_middle_tau","fp8_video_ffn","sparse_summaries","sparse_start_step","fast_sparse",
        "condition_time","mode","attention","fusion","graphs","prefetch","fp8_fc2","bf16_video","reserve_bytes",
        "max_device_blocks","media","adapters","integrated_turbo"});
    auto& paths=obj.at("models");
    fields(paths,{"tokenizer","text_encoder","transformer","video_vae","audio_vae","task","crisp_vae"});
    uc_models models{UC_ABI_VERSION,string(paths,"tokenizer"),string(paths,"text_encoder"),string(paths,"transformer"),
                     string(paths,"video_vae"),string(paths,"audio_vae"),option(paths,"task",UC_FL2VA,{"fl2va","ref2va"}),
                     paths.contains("crisp_vae") ? string(paths,"crisp_vae") : nullptr};
    auto r=uc_default_request();
    r.prompt=string(obj,"prompt");
    r.frames=integer(obj,"frames");
    r.height=integer(obj,"height");
    r.width=integer(obj,"width");
    undercrank::geometry(r.frames,r.height,r.width);
    r.seed=integer(obj,"seed",UINT64_MAX);
    if (obj.contains("steps")) r.steps=integer(obj,"steps",4096);
    r.video_shift=obj.value("video_shift",r.video_shift);
    r.audio_shift=obj.value("audio_shift",r.audio_shift);
    r.condition_time=obj.value("condition_time",r.condition_time);
    r.mode=option(obj,"mode",UC_REFERENCE,{"reference","balanced","fast","experimental"});
    r.attention=option(obj,"attention",UC_DEFAULT_ATTENTION,{"auto","native","cudnn","sage"});
    auto toggle=[&](const char* key) {return option(obj,key,UC_AUTO,{"auto","off","on"});};
    r.fusion=toggle("fusion");
    r.graphs=toggle("graphs");
    r.prefetch=toggle("prefetch");
    r.fp8_fc2=toggle("fp8_fc2");
    r.bf16_video=toggle("bf16_video");
    r.keep_layers=r.reuse_conditions=UC_OFF;
    if (obj.contains("reserve_bytes")) r.reserve_bytes=integer(obj,"reserve_bytes",SIZE_MAX);
    if (obj.contains("max_device_blocks")) r.max_device_blocks=integer(obj,"max_device_blocks",50);
    r.integrated_turbo=obj.value("integrated_turbo",false);
    std::vector<uc_adapter> adapters;
    std::vector<uc_media> media;
    std::vector<std::vector<uint8_t>> pictures;
    std::vector<std::vector<float>> sounds;
    for (auto key:{"adapters","media"}) {
        if (!obj.contains(key)) obj[key]=Json::array();
        if (!obj.at(key).is_array()) throw std::invalid_argument(std::string(key)+" must be an array");
    }
    for (auto& item:obj.at("adapters")) {
        fields(item,{"path","kind","strength","alpha"});
        adapters.push_back({string(item,"path"),option(item,"kind",UC_ORDINARY,{"ordinary","ref_turbo_v11"}),
                            item.value("strength",1.f),item.value("alpha",0.f)});
    }
    for (auto& item:obj.at("media")) {
        fields(item,{"kind","rgb","pcm","frames","width","height"});
        if (!item.contains("kind")) throw std::invalid_argument("media requires kind");
        uc_media m{};
        m.kind=option(item,"kind",UC_IMAGE,{"first","last","image","video","audio"});
        if (m.kind!=UC_AUDIO) {
            m.frames=item.contains("frames") ? int(integer(item,"frames",r.frames)) : 1;
            m.width=item.contains("width") ? int(integer(item,"width",8192)) : r.width;
            m.height=item.contains("height") ? int(integer(item,"height",8192)) : r.height;
            auto& data=pictures.emplace_back(read<uint8_t>(string(item,"rgb"),std::size_t(m.frames)*m.height*m.width*3,true));
            m.rgb=data.data();
            m.rgb_bytes=data.size();
        } else if (item.contains("rgb") || item.contains("frames") || item.contains("height") || item.contains("width"))
            throw std::invalid_argument("audio must not include visual fields");
        if (item.contains("pcm")) {
            auto& data=sounds.emplace_back(read<float>(string(item,"pcm"),2*4096*800,false));
            m.pcm=data.data();
            m.pcm_values=data.size();
        }
        media.push_back(m);
    }
    r.media=media.data();
    r.media_count=media.size();
    r.adapters=adapters.data();
    r.adapter_count=adapters.size();
    uc_session* handle=nullptr;
    if (uc_create(&models,&handle)!=UC_OK) throw std::runtime_error(uc_last_error());
    std::unique_ptr<uc_session,decltype(&uc_destroy)> owner(handle,uc_destroy);
    uc_result* result=nullptr;
    std::signal(SIGINT,interrupt);
    int keep=obj.contains("sparse_keep_percent") ? integer(obj,"sparse_keep_percent",100) : 0;
    if (obj.contains("sparse_tau") && !obj.at("sparse_tau").is_number())
        throw std::invalid_argument("sparse_tau must be numeric");
    double requested=obj.value("sparse_tau",0.);
    float tau=static_cast<float>(requested);
    if (!std::isfinite(tau) || requested<0 || (requested>0 && (!tau || keep)))
        throw std::invalid_argument("choose a positive finite sparse_tau or sparse_keep_percent");
    bool summaries=obj.value("sparse_summaries",true);
    int first=obj.contains("sparse_start_step") ? int(integer(obj,"sparse_start_step",3)) : 3;
    bool automatic=obj.value("fast_sparse",true);
    if (obj.contains("sparse_start_step") && (first<2 || (!tau && !(r.mode==UC_FAST && automatic))))
        throw std::invalid_argument("sparse_start_step requires fast sparse attention or a positive sparse_tau and step 2 or 3");
    if ((tau || keep) && r.mode!=UC_EXPERIMENTAL)
        throw std::invalid_argument("explicit sparse settings require experimental mode");
    if (r.mode==UC_FAST && automatic && !summaries)
        throw std::invalid_argument("fast sparse attention requires summaries");
    uc_status status;
    const bool video_fp8=obj.value("fp8_video_ffn",false);
    if (obj.contains("sparse_middle_tau") && !obj.at("sparse_middle_tau").is_number())
        throw std::invalid_argument("sparse_middle_tau must be numeric");
    const double value=obj.value("sparse_middle_tau",0.);
    const float middle=static_cast<float>(value);
    if (value!=0 && (!std::isfinite(middle) || middle<=0))
        throw std::invalid_argument("sparse_middle_tau must be positive or zero");
    if (middle || video_fp8)
        status=uc_generate_tuned(handle,&r,keep,tau,summaries,obj.contains("sparse_start_step")?first:0,
                                 automatic,middle,video_fp8,report,&begin,&result);
    else if (tau>0) status=uc_generate_sparse_dynamic_from(handle,&r,tau,summaries,first,report,&begin,&result);
    else if (obj.contains("sparse_start_step")) status=uc_generate_fast_from(handle,&r,first,report,&begin,&result);
    else if (keep || !automatic) status=uc_generate_sparse(handle,&r,keep,summaries,report,&begin,&result);
    else status=uc_generate(handle,&r,report,&begin,&result);
    if (status==UC_CANCELLED) return 130;
    if (status!=UC_OK) throw std::runtime_error(uc_last_error());
    std::unique_ptr<uc_result,decltype(&uc_release)> data(result,uc_release);
    double generated=seconds(begin);
    auto stats=uc_statistics(result);
    auto execution=uc_execution(result);
    auto conditioning=uc_conditioning(result);
    auto pipeline=uc_pipeline(result);
    size_t bytes=0,values=0;
    auto rgb=uc_rgb(result,&bytes);
    auto pcm=uc_pcm(result,&values);
    if (!fs::create_directory(directory)) throw std::runtime_error("cannot create output directory");
    write(directory/"video.rgb",rgb,bytes);
    write(directory/"audio.f32le",pcm,values*sizeof(float));
    Json info={{"frames",r.frames},{"height",r.height},{"width",r.width},{"fps",24},{"sample_rate",32000},
               {"samples_per_channel",values/2},{"steps",r.steps},{"seed",r.seed},{"mode",obj.value("mode","reference")},
               {"sparse_keep_percent",keep},{"sparse_summaries",summaries},{"sparse_updates",uc_sparse_updates(result)},
               {"sparse_tau",uc_sparse_tau(result)},{"sparse_retained_percent",uc_sparse_retained_percent(result)},
               {"sparse_reason",uc_sparse_reason(result)},{"sparse_middle_tau",uc_sparse_middle_tau(result)},
               {"fp8_video_ffn",video_fp8},
               {"sparse_start_step",uc_sparse_updates(result) ? r.steps-uc_sparse_updates(result)+1 : 0},
               {"resident",stats.resident},{"streamed",stats.streamed},{"graph_launches",stats.graph_launches},
               {"text_prefetch",bool(conditioning.text_prefetch)},
               {"parallel_reference",bool(conditioning.parallel_reference)},
               {"parallel_model",bool(pipeline.parallel_model)},{"reused_images",pipeline.reused_images},
               {"model_advised_bytes",pipeline.model_advised_bytes},{"decoder_advised_bytes",pipeline.decoder_advised_bytes},
               {"parallel_decoder_weights",bool(pipeline.parallel_decoder_weights)},
               {"pipelined_upload",bool(execution.pipelined_upload)},{"video_path",execution.video_path},
               {"video_reason",execution.video_reason},{"video_workspace_bytes",execution.video_workspace_bytes},
               {"video_cudnn_attention",bool(execution.video_cudnn_attention)},
               {"uploaded_bytes",stats.uploaded_bytes},{"pinned_bytes",stats.pinned_bytes},{"free_after_load",stats.free_after_load},
               {"crisp_vae",models.crisp_vae!=nullptr},{"attention",int(stats.attention)},{"fp8_fc2",bool(stats.fp8_fc2)},
               {"generation_seconds",generated},{"with_raw_io_seconds",seconds(begin)}};
    auto json=info.dump(2)+"\n";
    write(directory/"result.json",json.data(),json.size());
    std::cout<<json;
    return 0;
}
