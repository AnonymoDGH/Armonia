#pragma once
#include "core/tensor.h"

namespace armonia {

struct Linear : Module {
    Tensor w, b;
    bool has_bias;
    Matrix xin;

    Linear(int in_f, int out_f, bool bias=true) : has_bias(bias) {
        float k=std::sqrt(1.0f/in_f);
        static std::mt19937 gen(42);
        std::uniform_real_distribution<float> d(-k,k);
        Matrix m(out_f,in_f); for(int i=0;i<out_f;i++) for(int j=0;j<in_f;j++) m(i,j)=d(gen);
        w=Tensor(m,true);
        if(bias) b=Tensor(Matrix::Zero(out_f,1),true);
    }

    Matrix forward(const Matrix& x) {
        xin=x;
        Matrix r=x*w.data.transpose();
        if(has_bias) for(int i=0;i<r.rows();i++) r.row(i)+=b.data.col(0).transpose();
        return r;
    }

    Matrix backward(const Matrix& g) {
        // dw = g^T * x
        w.grad=g.transpose()*xin;
        if(has_bias){
            b.grad.setZero();
            for(int i=0;i<g.cols();i++) b.grad.col(0)+=g.col(i);
        }
        return g*w.data;
    }

    std::vector<Tensor*> params() override { return has_bias ? std::vector<Tensor*>{&w,&b} : std::vector<Tensor*>{&w}; }
};

struct Embedding : Module {
    Tensor w;
    Embedding(int vocab, int dim) {
        float k=std::sqrt(1.0f/dim);
        static std::mt19937 gen(42);
        std::uniform_real_distribution<float> d(-k,k);
        Matrix m(vocab,dim); for(int i=0;i<vocab;i++) for(int j=0;j<dim;j++) m(i,j)=d(gen);
        w=Tensor(m,true);
    }
    Matrix forward(const std::vector<int>& idx) {
        Matrix o(idx.size(),w.data.cols());
        for(size_t i=0;i<idx.size();i++) o.row(i)=w.data.row(idx[i]);
        return o;
    }
    void backward(const std::vector<int>& idx, const Matrix& g) {
        for(size_t i=0;i<idx.size();i++) w.grad.row(idx[i])+=g.row(i);
    }
    std::vector<Tensor*> params() override { return {&w}; }
};

struct PositionalEncoding : Module {
    Matrix pe;
    PositionalEncoding(int max_len, int dim) {
        pe=Matrix::Zero(max_len,dim);
        for(int p=0;p<max_len;p++) for(int i=0;i<dim;i+=2){
            float d=std::exp(i*-std::log(10000.0f)/dim);
            pe(p,i)=std::sin(p*d);
            if(i+1<dim) pe(p,i+1)=std::cos(p*d);
        }
    }
    Matrix forward(int seq_len) { return pe.topRows(seq_len); }
    std::vector<Tensor*> params() override { return {}; }
};

struct LayerNorm : Module {
    Tensor g, b;
    float eps;
    Matrix xin, xnorm;
    Vector rstd;

    LayerNorm(int dim, float eps_=1e-5f) : eps(eps_) {
        g=Tensor(Matrix::Ones(1,dim),true);
        b=Tensor(Matrix::Zero(1,dim),true);
    }

    Matrix forward(const Matrix& x) {
        int d=x.cols();
        xin=x;
        Vector m=x.rowwise().mean();
        Matrix c=x-m.replicate(1,d);
        Vector v=(c.array().square()).rowwise().mean();
        rstd=(v.array()+eps).inverse().sqrt();
        xnorm=c.array().colwise()*rstd.array();
        return xnorm.array().rowwise()*g.data.array().row(0)+b.data.row(0).replicate(x.rows(),1).array();
    }

    Matrix backward(const Matrix& grad) {
        int b_=xin.rows(), d=xin.cols();
        // dg, db
        for(int j=0;j<d;j++){
            float sg=0,sb=0;
            for(int i=0;i<b_;i++){sg+=grad(i,j)*xnorm(i,j);sb+=grad(i,j);}
            g.grad(0,j)=sg; b.grad(0,j)=sb;
        }
        // dx
        Matrix dx(b_,d); float s=1.0f/d;
        for(int i=0;i<b_;i++){
            float mg=0, mxg=0;
            for(int j=0;j<d;j++){
                float v=grad(i,j)*g.data(0,j);
                mg+=v; mxg+=v*xin(i,j);
            }
            float m1=mg*s, m2=mxg*s, r=rstd(i);
            for(int j=0;j<d;j++){
                float v=grad(i,j)*g.data(0,j);
                dx(i,j)=r*(v-m1)-r*r*r*xin(i,j)*m2;
            }
        }
        return dx;
    }

    std::vector<Tensor*> params() override { return {&g,&b}; }
};

} // namespace armonia
