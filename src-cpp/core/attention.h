#pragma once
#include "core/tensor.h"
#include "core/layers.h"

namespace armonia {

struct MultiHeadAttention : Module {
    Linear q_proj, k_proj, v_proj, o_proj;
    int n_heads, head_dim, hidden;
    float scale;

    // cached
    Matrix x_cache;
    std::vector<Matrix> Qh, Kh, Vh, attn_h, out_h;

    MultiHeadAttention(int h, int n)
        : q_proj(h,h,false), k_proj(h,h,false), v_proj(h,h,false), o_proj(h,h,false),
          n_heads(n), head_dim(h/n), hidden(h) {
        scale=1.0f/std::sqrt((float)head_dim);
    }

    Matrix forward(const Matrix& x, bool causal=true) {
        x_cache=x;
        int s=x.rows();
        Qh.resize(n_heads); Kh.resize(n_heads); Vh.resize(n_heads);
        attn_h.resize(n_heads); out_h.resize(n_heads);

        Matrix Qall=q_proj.forward(x);
        Matrix Kall=k_proj.forward(x);
        Matrix Vall=v_proj.forward(x);

        Matrix out(s, hidden);
        for(int h=0;h<n_heads;h++){
            int off=h*head_dim;
            Qh[h]=Qall.block(0,off,s,head_dim);
            Kh[h]=Kall.block(0,off,s,head_dim);
            Vh[h]=Vall.block(0,off,s,head_dim);

            Matrix sc=Qh[h]*Kh[h].transpose()*scale;
            if(causal){
                for(int i=0;i<s;i++)
                    for(int j=i+1;j<s;j++)
                        sc(i,j)=-1e9f;
            }
            attn_h[h]=softmax(sc);
            out_h[h]=attn_h[h]*Vh[h];
            out.block(0,off,s,head_dim)=out_h[h];
        }
        return o_proj.forward(out);
    }

    Matrix backward(const Matrix& grad) {
        int s=x_cache.rows();
        // o_proj backward gives (seq, hidden)
        Matrix dout=o_proj.backward(grad);

        Matrix dQall=Matrix::Zero(s,hidden);
        Matrix dKall=Matrix::Zero(s,hidden);
        Matrix dVall=Matrix::Zero(s,hidden);

        for(int h=0;h<n_heads;h++){
            int off=h*head_dim;
            Matrix da=Matrix(dout.block(0,off,s,head_dim));
            int nh=s;

            // dV = attn^T * da
            Matrix dV=attn_h[h].transpose()*da;

            // dattn = da * V^T
            Matrix dAt=da*Vh[h].transpose();

            // softmax backward: ds = attn * (dattn - sum(attn * dattn, -1))
            Matrix ds(nh,nh);
            for(int i=0;i<nh;i++){
                float sum=0;
                for(int j=0;j<nh;j++) sum+=attn_h[h](i,j)*dAt(i,j);
                for(int j=0;j<nh;j++) ds(i,j)=attn_h[h](i,j)*(dAt(i,j)-sum);
            }

            // dQ = ds * K / scale
            Matrix dQ=ds*Kh[h]*scale;
            // dK = ds^T * Q / scale
            Matrix dK=ds.transpose()*Qh[h]*scale;

            dQall.block(0,off,s,head_dim)=dQ;
            dKall.block(0,off,s,head_dim)=dK;
            dVall.block(0,off,s,head_dim)=dV;
        }

        return q_proj.backward(dQall)+k_proj.backward(dKall)+v_proj.backward(dVall);
    }

    std::vector<Tensor*> params() override {
        auto p=q_proj.params(); auto kp=k_proj.params(); auto vp=v_proj.params(); auto op=o_proj.params();
        p.insert(p.end(),kp.begin(),kp.end()); p.insert(p.end(),vp.begin(),vp.end()); p.insert(p.end(),op.begin(),op.end());
        return p;
    }
};

struct FeedForward : Module {
    Linear gate, up, down;
    Matrix g_cache, u_cache, x_cache;

    FeedForward(int h, int i) : gate(h,i,false), up(h,i,false), down(i,h,false) {}

    Matrix forward(const Matrix& x) {
        x_cache=x;
        Matrix g1=gate.forward(x);
        g_cache=Matrix(g1.rows(),g1.cols());
        for(int i=0;i<g1.rows();i++) for(int j=0;j<g1.cols();j++)
            g_cache(i,j)=g1(i,j)/(1.0f+std::exp(-g1(i,j)));
        u_cache=up.forward(x);
        return down.forward(g_cache.cwiseProduct(u_cache));
    }

    Matrix backward(const Matrix& g) {
        Matrix d=down.backward(g);
        Matrix dg=d.cwiseProduct(u_cache);
        Matrix du=d.cwiseProduct(g_cache);
        Matrix dg2(dg.rows(),dg.cols());
        for(int i=0;i<dg.rows();i++) for(int j=0;j<dg.cols();j++){
            float s=1.0f/(1.0f+std::exp(-g_cache(i,j)));
            dg2(i,j)=dg(i,j)*(s+g_cache(i,j)*(1.0f-s));
        }
        return gate.backward(dg2)+up.backward(du);
    }

    std::vector<Tensor*> params() override {
        auto p=gate.params(); auto pu=up.params(); auto pd=down.params();
        p.insert(p.end(),pu.begin(),pu.end()); p.insert(p.end(),pd.begin(),pd.end());
        return p;
    }
};

struct DecoderLayer : Module {
    LayerNorm ln1, ln2;
    MultiHeadAttention attn;
    FeedForward ffn;
    Matrix x_cache, a_cache, h1_cache;

    DecoderLayer(int h, int heads, int inter) : ln1(h), ln2(h), attn(h,heads), ffn(h,inter) {}

    Matrix forward(const Matrix& x, bool causal=true) {
        x_cache=x;
        Matrix n1=ln1.forward(x);
        a_cache=attn.forward(n1,causal);
        h1_cache=x+a_cache;
        Matrix n2=ln2.forward(h1_cache);
        Matrix f=ffn.forward(n2);
        return h1_cache+f;
    }

    Matrix backward(const Matrix& g) {
        // residual: g comes in, h1_cache + f -> so d(h1) = g, df = g
        Matrix df=ffn.backward(g);
        Matrix dh1=ln2.backward(df)+g;
        // h1_cache = x + a_cache -> so dx = dh1, da = dh1
        Matrix d_a=dh1;
        Matrix dx_skip=dh1;
        Matrix d_a2=attn.backward(d_a);
        Matrix dx=ln1.backward(d_a2)+dx_skip;
        return dx;
    }

    std::vector<Tensor*> params() override {
        auto p=ln1.params(); auto ap=attn.params(); auto fp=ffn.params(); auto lp=ln2.params();
        p.insert(p.end(),ap.begin(),ap.end()); p.insert(p.end(),fp.begin(),fp.end()); p.insert(p.end(),lp.begin(),lp.end());
        return p;
    }
};

struct TransformerDecoder : Module {
    std::vector<DecoderLayer> layers;
    LayerNorm final_norm;
    int n_layers;

    TransformerDecoder(int nl, int h, int heads, int inter) : n_layers(nl), final_norm(h) {
        for(int i=0;i<nl;i++) layers.emplace_back(h,heads,inter);
    }

    Matrix forward(const Matrix& x, bool causal=true) {
        Matrix h=x;
        for(auto& l:layers) h=l.forward(h,causal);
        return final_norm.forward(h);
    }

    Matrix backward(const Matrix& g) {
        Matrix h=final_norm.backward(g);
        for(int i=n_layers-1;i>=0;i--) h=layers[i].backward(h);
        return h;
    }

    std::vector<Tensor*> params() override {
        std::vector<Tensor*> p;
        for(auto& l:layers){auto lp=l.params();p.insert(p.end(),lp.begin(),lp.end());}
        auto fp=final_norm.params(); p.insert(p.end(),fp.begin(),fp.end());
        return p;
    }
};

struct ArmoniaModel : Module {
    Embedding tok_emb;
    PositionalEncoding pos_enc;
    TransformerDecoder decoder;
    Linear lm_head;
    int vocab_size, hidden_size;

    ArmoniaModel(int vocab=2000, int h=384, int heads=6, int inter=1536, int layers=6, int max_len=512)
        : tok_emb(vocab,h), pos_enc(max_len,h), decoder(layers,h,heads,inter), lm_head(h,vocab,false),
          vocab_size(vocab), hidden_size(h) {}

    Matrix forward(const std::vector<int>& input_ids, bool causal=true) {
        int len=(int)input_ids.size();
        if(len>255) len=255;
        std::vector<int> ids(input_ids.begin(),input_ids.begin()+len);
        Matrix e=tok_emb.forward(ids);
        e=e+pos_enc.forward(len);
        Matrix h=decoder.forward(e,causal);
        return lm_head.forward(h);
    }

    // backward through entire model. grad is from loss (seq, vocab)
    void backward(const std::vector<int>& input_ids, const Matrix& loss_grad) {
        // lm_head backward
        Matrix d_decoder=lm_head.backward(loss_grad);
        // decoder backward
        Matrix d_emb=decoder.backward(d_decoder);
        // embedding backward (pos_enc has no params)
        tok_emb.backward(input_ids, d_emb);
    }

    std::vector<int> generate(const std::vector<int>& input_ids, int max_tokens=128, float temp=0.8f, int top_k=20) {
        std::vector<int> result=input_ids;
        static std::mt19937 gen(42);
        int total=input_ids.size();
        for(int t=0;t<max_tokens;t++){
            Matrix logits=forward(result,true);
            Vector last=logits.row(logits.rows()-1);
            if(temp>0) last/=temp;
            last(0)=-1e9f;
            if(top_k>0&&top_k<vocab_size){
                std::vector<std::pair<float,int>> sv;
                for(int i=0;i<vocab_size;i++) sv.push_back({last(i),i});
                std::sort(sv.begin(),sv.end(),[](auto& a,auto& b){return a.first>b.first;});
                float th=sv[top_k-1].first;
                for(int i=0;i<vocab_size;i++) if(last(i)<th) last(i)=-1e9f;
            }
            float m=last.maxCoeff();
            Vector p=(last.array()-m).exp(); p/=p.sum();
            float r=std::uniform_real_distribution<float>(0,1)(gen);
            float cs=0; int next=2;
            for(int i=0;i<vocab_size;i++){cs+=p(i);if(r<cs){next=i;break;}}
            if(next==2) break;
            result.push_back(next);
            total++;
            if(total>=255) break;
        }
        return result;
    }

    std::vector<Tensor*> params() override {
        auto p=tok_emb.params();
        auto dp=decoder.params();
        auto hp=lm_head.params();
        p.insert(p.end(),dp.begin(),dp.end()); p.insert(p.end(),hp.begin(),hp.end());
        return p;
    }
};

} // namespace armonia
