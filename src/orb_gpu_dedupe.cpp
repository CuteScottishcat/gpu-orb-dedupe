#include <opencv2/core.hpp>
#include <opencv2/core/cuda.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/cudafeatures2d.hpp>
#include <opencv2/cudaarithm.hpp>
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
static const double COLOR_TH = 5.0;
static const int MIN_GOOD = 15;
static const int MIN_INLIERS = 20;
static const double MIN_RATIO = 0.50;

struct Feat {
    cv::Mat gray;
    cv::Mat desc;
    std::vector<cv::KeyPoint> kp;
    cv::Mat color;
    std::string name;
};

static cv::Mat makeColor(const cv::Mat& bgr) {
    cv::Mat small;
    cv::resize(bgr, small, cv::Size(8, 8), 0, 0, cv::INTER_AREA);
    cv::Mat rgb;
    cv::cvtColor(small, rgb, cv::COLOR_BGR2RGB);
    return rgb.reshape(1, 1).clone();
}

static double colorDist(const cv::Mat& a, const cv::Mat& b) {
    if (a.empty() || b.empty() || a.total() != b.total()) return 255.0;
    cv::Mat d;
    cv::absdiff(a, b, d);
    cv::Scalar m = cv::mean(d);
    return (m[0] + m[1] + m[2]) / 3.0;
}

static cv::Ptr<cv::cuda::ORB> makeGpuOrb() {
    return cv::cuda::ORB::create(NF, 1.2f, 8, 31, 0, 2, cv::ORB::HARRIS_SCORE, 31, 12, false);
}

static cv::Ptr<cv::ORB> makeCpuOrb() {
    return cv::ORB::create(NF, 1.2f, 8, 31, 0, 2, cv::ORB::HARRIS_SCORE, 31, 12);
}

static int ransacHomographyInliers(const std::vector<cv::Point2f>& a, const std::vector<cv::Point2f>& b) {
    const int n = (int)a.size();
    if (n < 4 || b.size() != a.size()) return 0;
    cv::RNG rng(0x5eed1234);
    int best = 0;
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
        if (inl > best) best = inl;
    }
    return best;
}

static bool orbConfirm(const Feat& a, const Feat& b) {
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
    int inl = ransacHomographyInliers(pa, pb);
    double ratio = (double)inl / (double)good.size();
    return inl >= MIN_INLIERS && ratio >= MIN_RATIO;
}

static bool loadFeat(const std::string& path, const std::string& name, Feat& out, cv::cuda::ORB* gpuOrb, bool useGpu, bool& gpuOk, std::string& err) {
    cv::Mat bgr = cv::imread(path, cv::IMREAD_COLOR);
    if (bgr.empty()) { err = "imread failed: " + path; return false; }
    cv::Mat gray;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    out.name = name; out.gray = gray; out.color = makeColor(bgr);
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
            feats.push_back(std::move(f));
        }
        std::vector<int> kept, dropped;
        std::vector<std::string> reasons;
        for (int i = 0; i < (int)feats.size(); ++i) {
            bool dup = false; int keepIdx = -1; std::string reason;
            for (int k : kept) {
                double cd = colorDist(feats[i].color, feats[k].color);
                if (cd <= COLOR_TH && orbConfirm(feats[i], feats[k])) {
                    dup = true; keepIdx = k; reason = "orb,color=" + std::to_string(cd); break;
                }
            }
            if (dup) { dropped.push_back(i); reasons.push_back(reason); }
            else kept.push_back(i);
        }
        std::cout << "{\"ok\":true,\"dropped\":[";
        for (size_t x = 0; x < dropped.size(); ++x) { if (x) std::cout << ","; std::cout << "{\"drop\":\"" << feats[dropped[x]].name << "\"}"; }
        std::cout << "]}\n";
        return 0;
    }
    std::cerr << "unknown mode\n"; return 2;
}
