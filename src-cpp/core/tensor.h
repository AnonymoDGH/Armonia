#pragma once
#define _USE_MATH_DEFINES
#include <cmath>
#include <Eigen>
#include <vector>
#include <random>
#include <iostream>
#include <fstream>

using Matrix = Eigen::MatrixXf;
using Vector = Eigen::VectorXf;

namespace armonia {

struct Tensor {
    Matrix data, grad;
    bool requires_grad = false;
    Tensor() : data(), grad() {}
    Tensor(int r, int c, bool rg = true) : data(Matrix::Zero(r, c)), grad(Matrix::Zero(r, c)), requires_grad(rg) {}
    Tensor(const Matrix& m, bool rg = true) : data(m), grad(Matrix::Zero(m.rows(),m.cols())), requires_grad(rg) {}
    int size() const { return data.size(); }
    void zero_grad() { grad.setZero(); }
    static Tensor random(int r, int c, float s=0.02f) {
        static std::mt19937 gen(42);
        std::normal_distribution<float> d(0,s);
        Matrix m(r,c); for(int i=0;i<r;i++) for(int j=0;j<c;j++) m(i,j)=d(gen);
        return Tensor(m, true);
    }
};

struct Module {
    virtual ~Module() = default;
    virtual std::vector<Tensor*> params() { return {}; }
    void zero_grad() { for(auto* p : params()) if(p) p->zero_grad(); }
    int64_t num_params() { int64_t n=0; for(auto* p : params()) n+=p->size(); return n; }
};

inline Matrix softmax(const Matrix& x) {
    Matrix r(x.rows(),x.cols());
    for(int i=0;i<x.rows();i++){float m=x.row(i).maxCoeff();Vector e=(x.row(i).array()-m).exp();r.row(i)=e/e.sum();}
    return r;
}

inline float cross_entropy(const Matrix& logits, const std::vector<int>& tgt) {
    float loss=0; for(int i=0;i<logits.rows();i++){float m=logits.row(i).maxCoeff();loss+=std::log((logits.row(i).array()-m).exp().sum())+m-logits(i,tgt[i]);}
    return loss/logits.rows();
}

inline Matrix ce_grad(const Matrix& logits, const std::vector<int>& tgt) {
    Matrix p=softmax(logits); for(int i=0;i<logits.rows();i++) p(i,tgt[i])-=1.0f;
    return p;
}

} // namespace armonia
