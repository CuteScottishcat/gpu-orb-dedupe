#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/cudafeatures2d.hpp>
#include <opencv2/cudaarithm.hpp>
#include "de2000.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static const int NF = 600;
static const int MIN_GOOD = 15;
static const int MIN_INLIERS = 20;
static const double MIN_RATIO = 0.50;

static double env_double(const char* name, double fallback) {
    const char* s = std::getenv(name);
    if (!s || !*s) return fallback;
    try {
        return std::stod(s);
    } catch (...) {
        return fallback;
    }
}

// Full-resolution CIEDE2000 decision thresholds. These are intentionally
// configurable so they can be calibrated against labelled same-color and
// color-variant pairs without rebuilding.
static const double COLOR_MEAN_TH = env_double("ORB_DE2000_MEAN_TH", 2.0);
static const double COLOR_P90_TH = env_double("ORB_DE2000_P90_TH", 5.0);
static const bool COLOR_DEBUG = []() {
    const char* s = std::getenv("ORB_DE2000_DEBUG");
    return s && *s && std::string(s) != "0";
}();

struct Feat {
    cv::Mat bgr;
    cv::Mat mask;  // optional foreground mask, same size as bgr
    cv::Mat desc;
    std::vector<cv::KeyPoint> kp;
    std::string name;
};

static cv::Ptr<cv::cuda::ORB> makeGpuOrb() {
    return cv::cuda::ORB::create(NF, 1.2f, 8, 31, 0, 2, cv::ORB::HARRIS_SCORE, 31, 12, false);
}

static cv::Ptr<cv::ORB> makeCpuOrb() {
    return cv::ORB::create(NF, 1.2f, 8, 31, 0, 2, cv::ORB::HARRIS_SCORE, 31, 12);
}

static int ransacHomographyInliers(const std::vector<cv::Point2f>& a,
                                   const std::vector<cv::Point2f>& b,
                                   cv::Mat* outH = nullptr) {
    const int n = (int)a.size();
    if (n < 4 || b.size() != a.size()) return 0;
    cv::RNG rng(0x5eed1234);
    int best = 0;
    cv::Mat bestH;
    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;
    for (int it = 0; it < 60; ++it) {
        for (int i = 0; i < 4; ++i) std::swap(idx[i], idx[i + rng.uniform(0, n - i)]);
        cv::Mat A = cv::Mat::zeros(8, 8, CV_64F);
        cv::Mat rhs = cv::Mat::zeros(8, 1, CV_64F);
        for (int i = 0; i < 4; ++i) {
            const cv::Point2f& p = a[idx[i]];
            const cv::Point2f& q = b[idx[i]];
            double x = p.x, y = p.y, u = q.x, v = q.y;
            A.at<double>(2*i, 0) = x; A.at<double>(2*i, 1) = y; A.at<double>(2*i, 2) = 1;
            A.at<double>(2*i, 6) = -u * x; A.at<double>(2*i, 7) = -u * y;
            rhs.at<double>(2*i, 0) = u;
            A.at<double>(2*i+1, 3) = x; A.at<double>(2*i+1, 4) = y; A.at<double>(2*i+1, 5) = 1;
            A.at<double>(2*i+1, 6) = -v * x; A.at<double>(2*i+1, 7) = -v * y;
            rhs.at<double>(2*i+1, 0) = v;
        }
        cv::Mat h;
        if (!cv::solve(A, rhs, h, cv::DECOMP_SVD)) continue;
        double h00 = h.at<double>(0), h01 = h.at<double>(1), h02 = h.at<double>(2);
        double h10 = h.at<double>(3), h11 = h.at<double>(4), h12 = h.at<double>(5);
        double h20 = h.at<double>(6), h21 = h.at<double>(7);
        int inl = 0;
        for (int i = 0; i < n; ++i) {
            double x = a[i].x, y = a[i].y;
            double w = h20 * x + h21 * y + 1.0;
            if (std::fabs(w) < 1e-12) continue;
            double u = (h00 * x + h01 * y + h02) / w;
            double v = (h10 * x + h11 * y + h12) / w;
            double dx = u - b[i].x, dy = v - b[i].y;
            if (dx * dx + dy * dy <= 25.0) ++inl;
        }
        if (inl > best) {
            best = inl;
            bestH = (cv::Mat_<double>(3, 3) << h00, h01, h02,
                                                h10, h11, h12,
                                                h20, h21, 1.0);
        }
    }
    if (outH) *outH = bestH;
    return best;
}

static bool orbMatch(const Feat& a, const Feat& b, cv::Mat& H) {
    if (a.desc.empty() || b.desc.empty() || a.kp.size() < 4 || b.kp.size() < 4) return false;
    cv::BFMatcher bf(cv::NORM_HAMMING, false);
    std::vector<std::vector<cv::DMatch>> knn;
    bf.knnMatch(a.desc, b.desc, knn, 2);
    std::vector<cv::DMatch> good;
    for (const auto& m : knn) {
        if (m.size() == 2 && m[0].distance < 0.75f * m[1].distance) good.push_back(m[0]);
    }
    if ((int)good.size() < MIN_GOOD) return false;
    std::vector<cv::Point2f> pa, pb;
    for (const auto& m : good) {
        pa.push_back(a.kp[m.queryIdx].pt);
        pb.push_back(b.kp[m.trainIdx].pt);
    }
    int inl = ransacHomographyInliers(pa, pb, &H);
    double ratio = (double)inl / (double)good.size();
    return inl >= MIN_INLIERS && ratio >= MIN_RATIO;
}

static bool gpuColorCheck(const cv::Mat& aBgr, const cv::Mat& bBgr,
                          const cv::Mat& maskA, const cv::Mat& maskB,
                          const cv::Mat& H, GpuDe2000Stats& stats, std::string& err) {
    if (aBgr.empty() || bBgr.empty() || H.empty()) {
        err = "empty image/homography";
        return false;
    }
    cv::Mat Hinv;
    if (cv::invert(H, Hinv, cv::DECOMP_SVD) == 0.0) {
        err = "homography is not invertible";
        return false;
    }
    cv::Mat warpedB;
    cv::warpPerspective(bBgr, warpedB, Hinv, aBgr.size(), cv::INTER_LINEAR,
                        cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    cv::Mat valid = cv::Mat::ones(bBgr.size(), CV_8U);
    cv::Mat validWarped;
    cv::warpPerspective(valid, validWarped, Hinv, aBgr.size(), cv::INTER_NEAREST,
                        cv::BORDER_CONSTANT, cv::Scalar(0));

    cv::Mat maskA8;
    if (!maskA.empty() && maskA.size() == aBgr.size()) {
        cv::threshold(maskA, maskA8, 127, 255, cv::THRESH_BINARY);
    } else {
        maskA8 = cv::Mat::ones(aBgr.size(), CV_8U) * 255;
    }
    cv::Mat maskB8;
    if (!maskB.empty() && maskB.size() == bBgr.size()) {
        cv::threshold(maskB, maskB8, 127, 255, cv::THRESH_BINARY);
    } else {
        maskB8 = cv::Mat::ones(bBgr.size(), CV_8U) * 255;
    }
    cv::Mat maskBWarped;
    cv::warpPerspective(maskB8, maskBWarped, Hinv, aBgr.size(), cv::INTER_NEAREST,
                        cv::BORDER_CONSTANT, cv::Scalar(0));
    cv::Mat common;
    cv::bitwise_and(maskA8, maskBWarped, common);
    cv::bitwise_and(common, validWarped, common);
    // Avoid the uncertain 1-2 px boundary of the foreground mask.
    cv::erode(common, common, cv::Mat(), cv::Point(-1, -1), 1);

    const cv::Mat aC = aBgr.isContinuous() ? aBgr : aBgr.clone();
    const cv::Mat bC = warpedB.isContinuous() ? warpedB : warpedB.clone();
    const cv::Mat mC = common.isContinuous() ? common : common.clone();
    if (aC.type() != CV_8UC3 || bC.type() != CV_8UC3) {
        err = "expected CV_8UC3 BGR images";
        return false;
    }
    if (cv::countNonZero(mC) == 0) {
        err = "empty foreground overlap";
        return false;
    }
    char errbuf[512] = {0};
    int rc = gpu_de2000_stats(aC.data, bC.data, mC.data,
                              aC.cols, aC.rows, &stats, errbuf, (int)sizeof(errbuf));
    if (rc != 0) {
        err = errbuf;
        return false;
    }
    return true;
}

static bool loadFeat(const std::string& path, const std::string& name, Feat& out, cv::cuda::ORB* gpuOrb, bool useGpu, bool& gpuOk, std::string& err) {
    cv::Mat bgr = cv::imread(path, cv::IMREAD_COLOR);
    if (bgr.empty()) { err = "imread failed: " + path; return false; }
    cv::Mat gray;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    out.name = name; out.bgr = bgr;
    try {
        if (useGpu) {
            if (!gpuOrb) throw std::runtime_error("no gpu orb");
            cv::cuda::GpuMat d_gray, d_kp, d_desc;
            d_gray.upload(gray);
            cv::cuda::Stream stream;
            gpuOrb->detectAndComputeAsync(d_gray, cv::noArray(), d_kp, d_desc, false, stream);
            stream.waitForCompletion();
            gpuOrb->convert(d_kp, out.kp);
            d_desc.download(out.desc);
            gpuOk = true;
        } else {
            auto cpu = makeCpuOrb();
            cpu->detectAndCompute(gray, cv::noArray(), out.kp, out.desc);
        }
    } catch (const std::exception& e) {
        err = std::string("gpu orb error: ") + e.what();
        return false;
    }
    return true;
}

static int runBench(const std::string& dir, int iters) {
    std::vector<cv::String> files;
    cv::glob(dir + "/*.jpg", files, false);
    if (files.empty()) { std::cerr << "no jpg\n"; return 2; }
    std::vector<cv::Mat> grays;
    for (auto& f : files) { cv::Mat im = cv::imread(f, cv::IMREAD_GRAYSCALE); if (!im.empty()) grays.push_back(im); }
    std::cout << "files=" << grays.size() << " cpu_orb_iters=" << iters << "\n";
    auto cpu = makeCpuOrb();
    std::vector<cv::KeyPoint> ckp; cv::Mat cdes;
    std::vector<cv::KeyPoint> kpInfo;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iters; ++it) for (auto& g : grays) cpu->detectAndCompute(g, cv::noArray(), ckp, cdes);
    auto t1 = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    auto gpu = makeGpuOrb();
    cv::cuda::GpuMat dg, dk, dd; cv::cuda::Stream st;
    std::vector<cv::KeyPoint> gkp; cv::Mat gdes;
    // warmup
    for (auto& g : grays) { dg.upload(g); gpu->detectAndComputeAsync(dg, cv::noArray(), dk, dd, false, st); st.waitForCompletion(); }
    auto t2 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iters; ++it) for (auto& g : grays) {
        dg.upload(g); gpu->detectAndComputeAsync(dg, cv::noArray(), dk, dd, false, st); st.waitForCompletion();
    }
    auto t3 = std::chrono::high_resolution_clock::now();
    double gpu_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / iters;
    gpu->convert(dk, kpInfo);
    std::cout << "cpu_orb_detect_ms=" << cpu_ms << " gpu_orb_detect_ms=" << gpu_ms << " speedup=" << (cpu_ms / gpu_ms) << " last_gpu_kp=" << kpInfo.size() << "\n";
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::cerr << "usage: orb_gpu_dedupe.exe bench <dir> [iters] | dedupe <cache_dir> <hash>...\n"; return 2; }
    std::string mode = argv[1];
    if (mode == "bench") {
        return runBench(argv[2], argc > 3 ? atoi(argv[3]) : 5);
    }
    if (mode == "dedupe") {
        if (argc < 4) { std::cerr << "missing hashes\n"; return 2; }
        std::string dir = argv[2];
        std::vector<std::string> names;
        for (int i = 3; i < argc; ++i) names.push_back(argv[i]);
        auto gpu = makeGpuOrb();
        bool gpuOk = false; std::string err;
        std::vector<Feat> feats;
        for (auto& h : names) {
            Feat f;
            if (!loadFeat(dir + "/" + h + ".jpg", h, f, gpu.get(), true, gpuOk, err)) {
                std::cout << "{\"ok\":false,\"error\":\"" << err << "\"}\n"; return 1;
            }
            f.mask = cv::imread(dir + "/" + h + "_mask.png", cv::IMREAD_GRAYSCALE);
            feats.push_back(std::move(f));
        }
        std::vector<int> kept, dropped;
        std::vector<GpuDe2000Stats> dropped_stats;
        for (int i = 0; i < (int)feats.size(); ++i) {
            bool dup = false;
            GpuDe2000Stats chosen;
            for (int k : kept) {
                cv::Mat H;
                if (!orbMatch(feats[i], feats[k], H)) continue;
                GpuDe2000Stats st;
                std::string cerr;
                if (!gpuColorCheck(feats[i].bgr, feats[k].bgr,
                                   feats[i].mask, feats[k].mask, H, st, cerr)) {
                    std::cerr << "[color] " << feats[i].name << " vs " << feats[k].name
                              << ": " << cerr << "\n";
                    continue;
                }
                if (COLOR_DEBUG) {
                    std::cerr << "[de2000] " << feats[i].name << " vs " << feats[k].name
                              << " mean=" << st.mean << " p90=" << st.p90
                              << " pixels=" << st.pixels << "\n";
                }
                if (st.mean <= COLOR_MEAN_TH && st.p90 <= COLOR_P90_TH) {
                    dup = true;
                    chosen = st;
                    break;
                }
            }
            if (dup) {
                dropped.push_back(i);
                dropped_stats.push_back(chosen);
            } else {
                kept.push_back(i);
            }
        }
        std::cout << "{\"ok\":true,\"dropped\":[";
        for (size_t x = 0; x < dropped.size(); ++x) {
            if (x) std::cout << ",";
            const GpuDe2000Stats& s = dropped_stats[x];
            std::cout << "{\"drop\":\"" << feats[dropped[x]].name
                      << "\",\"mean\":" << s.mean
                      << ",\"p90\":" << s.p90
                      << ",\"pixels\":" << s.pixels << "}";
        }
        std::cout << "]}\n";
        return 0;
    }
    std::cerr << "unknown mode\n"; return 2;
}
