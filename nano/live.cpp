#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>

struct Detection {
    cv::Rect box;
    int cls;
    float score;
};
const char *names[] = {"capacete", "luvas", "colete", "botas", "oculos", "pessoa",
                       "sem capacete", "sem oculos", "sem luvas", "sem botas", "empilhadeira", "sem colete"};
constexpr int side = 320;

void annotate(cv::Mat &frame, Ort::Session &session) {
    const float scale = float(side) / std::max(frame.cols, frame.rows);
    cv::Mat resized, square(side, side, CV_8UC3, cv::Scalar::all(114));
    cv::resize(frame, resized, {}, scale, scale);
    int left = (side - resized.cols) / 2, top = (side - resized.rows) / 2;
    resized.copyTo(square(cv::Rect(left, top, resized.cols, resized.rows)));
    cv::Mat rgb;
    cv::cvtColor(square, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32F, 1./255.);
    std::vector<float> pixels(3*side*side);
    std::vector<cv::Mat> planes;
    for (int i=0; i<3; ++i)
        planes.emplace_back(side, side, CV_32F, pixels.data()+i*side*side);
    cv::split(rgb, planes);
    const std::array<int64_t,4> shape{1,3,side,side};
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto input = Ort::Value::CreateTensor<float>(memory, pixels.data(), pixels.size(), shape.data(), shape.size());
    const char *inputs[]={"images"}, *outputs[]={"output0"};
    auto out = session.Run(Ort::RunOptions{nullptr}, inputs, &input, 1, outputs, 1);
    auto dims = out[0].GetTensorTypeAndShapeInfo().GetShape();
    if (dims.size()!=3 || dims[0]!=1 || dims[1]!=16)
        throw std::runtime_error("Modelo incompativel com as 12 classes");
    int n = dims[2];
    auto ptr = out[0].GetTensorData<float>();
    std::vector<Detection> candidates, kept;
    for (int i=0; i<n; ++i) {
        int cls=0;
        for (int c=1; c<12; ++c)
            if (ptr[(4+c)*n+i] > ptr[(4+cls)*n+i]) cls=c;
        float score=ptr[(4+cls)*n+i];
        if (score < .25f) continue;
        float w=ptr[2*n+i], h=ptr[3*n+i];
        cv::Rect box(cvRound((ptr[i]-w/2-left)/scale), cvRound((ptr[n+i]-h/2-top)/scale),
                     cvRound(w/scale), cvRound(h/scale));
        box &= cv::Rect(0,0,frame.cols,frame.rows);
        if (box.area()>0) candidates.push_back({box,cls,score});
    }
    std::sort(candidates.begin(), candidates.end(), [](const Detection &a,const Detection &b){return a.score>b.score;});
    for (const auto &d: candidates) {
        bool overlap=false;
        for (const auto &k: kept) {
            int inter=(k.box & d.box).area();
            if (k.cls==d.cls && inter>.7f*(k.box.area()+d.box.area()-inter)) {overlap=true; break;}
        }
        if (overlap) continue;
        kept.push_back(d);
        cv::Scalar color=(d.cls>=6 && d.cls!=10) ? cv::Scalar(40,90,255) : cv::Scalar(60,220,80);
        cv::rectangle(frame,d.box,color,2);
        cv::putText(frame,cv::format("%s %.2f",names[d.cls],d.score),
                    {d.box.x,std::max(15,d.box.y-4)},cv::FONT_HERSHEY_SIMPLEX,.48,color,1,cv::LINE_AA);
    }
}

int main(int argc,char **argv) {
    if (argc!=3) {std::cerr<<"Uso: epi-live modelo.onnx dispositivo-ou-imagem\n"; return 2;}
    try {
        Ort::Env env(ORT_LOGGING_LEVEL_ERROR,"epi");
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(2);
        Ort::Session session(env,argv[1],opts);
        std::string source(argv[2]);
        cv::VideoCapture cap;
        cv::Mat frame;
        bool camera=source.compare(0,5,"/dev/")==0;
        if (camera) {
            if (!cap.open(source,cv::CAP_V4L2)) throw std::runtime_error("Falha ao abrir a Logitech");
            cap.set(cv::CAP_PROP_FOURCC,cv::VideoWriter::fourcc('M','J','P','G'));
            cap.set(cv::CAP_PROP_FRAME_WIDTH,640);
            cap.set(cv::CAP_PROP_FRAME_HEIGHT,480);
            cap.set(cv::CAP_PROP_BUFFERSIZE,1);
        } else frame=cv::imread(source);
        int count=0;
        int64_t start=cv::getTickCount();
        do {
            if (camera && !cap.read(frame)) throw std::runtime_error("Falha na captura");
            if (frame.empty()) throw std::runtime_error("Quadro vazio");
            annotate(frame,session);
            std::vector<uchar> jpeg;
            cv::imencode(".jpg",frame,jpeg,{cv::IMWRITE_JPEG_QUALITY,85});
            if (std::fwrite(jpeg.data(),1,jpeg.size(),stdout)!=jpeg.size() || std::fflush(stdout)!=0) return 1;
            ++count;
            if (count==1 || count%30==0)
                std::cerr<<count<<" quadros, "<<count*cv::getTickFrequency()/(cv::getTickCount()-start)<<" FPS\n";
        } while (camera);
    } catch (const std::exception &e) {std::cerr<<e.what()<<'\n'; return 1;}
}
