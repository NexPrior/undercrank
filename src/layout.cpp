#include <undercrank/layout.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace undercrank {
namespace {
constexpr int max_rows = 1000000;
void require(bool valid) {
    if (!valid) throw std::invalid_argument("invalid H3 sequence geometry or reference order");
}
void validate(Geometry g) {
    require(g.frames > 0 && g.frames <= max_rows && g.height > 0 && g.width > 0 &&
            g.height <= 2*max_rows && g.width <= 2*max_rows && !(g.height%2) && !(g.width%2) &&
            g.audio >= 0 && g.audio <= max_rows/2 &&
            1LL*g.frames*(g.height/2)*(g.width/2) + 2*g.audio <= max_rows);
}
double duration(int f) { return (f%5 == 0 ? 1 : 4)*(5./3.); }
float spatial(int i, int n, double root) {
    double ratio = n/root, start = .5*(1.-ratio);
    return float(32.*(start + i*((start+ratio-start)/(n/2))));
}
} // namespace

PackedLayout pack(Geometry target, std::span<const int> text, std::span<const Reference> refs) {
    validate(target);
    require(target.audio > 0 && !text.empty() && text.size() <= max_rows);
    PackedLayout p{};
    p.text_rows = int(text.size());
    for (int tag : text) {
        require(tag == 0 || tag == 1);
        p.tags.push_back(tag);
        p.positions.push_back({float(p.rows()),0,0});
    }
    auto append = [&](Geometry g, double origin) {
        validate(g);
        int area = (g.height/2)*(g.width/2);
        require(area*g.frames + 2*g.audio <= max_rows-p.rows());
        double root = std::sqrt(double(g.height)*g.width);
        for (int channel=0; channel<2; ++channel) {
            float w = spatial(channel*(g.width/2-1),g.width,root);
            for (int i=0;i<g.audio;++i) {
                p.audio.push_back(p.rows());
                p.tags.push_back(2);
                p.positions.push_back({float(origin+i),0,w});
            }
        }
        double elapsed = 0;
        for (int f=0; f<g.frames; ++f) {
            for (int i=0; i<area; ++i) {
                p.video.push_back(p.rows());
                p.tags.push_back(0);
                p.positions.push_back({float(origin+elapsed),spatial(i/(g.width/2),g.height,root),
                                       spatial(i%(g.width/2),g.width,root)});
            }
            elapsed += duration(f);
        }
        return std::max(elapsed,double(g.audio));
    };
    double clock = text.size();
    bool have_first=false, have_last=false, ref_mode=false;
    for (auto [kind,g] : refs) {
        using enum ReferenceKind;
        if (kind == first || kind == last) {
            require(!ref_mode && !have_last && (kind != first || !have_first));
            require(g.frames==1 && g.height==target.height && g.width==target.width && !g.audio);
            double offset = 0;
            if (kind == last) {
                have_last = true;
                for (int i=0; i<target.frames; ++i) offset += duration(i);
                offset -= duration(0);
            } else have_first = true;
            append(g,clock+offset);
        } else {
            require(!have_first && !have_last);
            ref_mode=true;
            if (kind == audio) {
                require(!g.frames && !g.height && !g.width && g.audio > 0 && g.audio <= (max_rows-p.rows())/2);
                const double root = std::sqrt(double(target.height)*target.width);
                for (int c=0;c<2;++c) for (int i=0;i<g.audio;++i) {
                    p.audio.push_back(p.rows());
                    p.tags.push_back(2);
                    p.positions.push_back({float(clock+i),0,spatial(c*(target.width/2-1),target.width,root)});
                }
                clock += g.audio;
            } else {
                require(kind == video || (kind == image && g.frames == 1 && !g.audio));
                auto span = append(g,clock);
                clock += kind == image ? 1. : span;
            }
        }
    }
    p.fixed_video=int(p.video.size());
    p.fixed_audio=int(p.audio.size());
    append(target,clock);
    return p;
}
} // namespace undercrank
