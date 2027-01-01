// Optional macOS CPU sampler for the fixed 6-layer, 32-channel experiment.
// The Python driver checks the native logits against the PyTorch model.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

constexpr int C = 32, T = 256, K = 256;
using Row = std::array<float, C>;
using Window = std::array<Row, T>;

void read_exact(void *p, size_t bytes) {
    if (fread(p, 1, bytes, stdin) != bytes) std::exit(2);
}

struct Linear {
    int in, out;
    std::vector<float> weight, bias;

    void load(int n, int m, bool has_bias = true) {
        in = n; out = m;
        weight.resize(n * m);
        read_exact(weight.data(), weight.size() * sizeof(float));
        if (has_bias) {
            bias.resize(m);
            read_exact(bias.data(), m * sizeof(float));
        }
    }

    void apply(const float *x, float *y, int rows = 1) const {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, out, in,
                    1, x, in, weight.data(), in, 0, y, out);
        if (!bias.empty())
            for (int i = 0; i < rows * out; ++i) y[i] += bias[i % out];
    }
};

struct Layer {
    Linear taps, project;
    Window features{}, skips{};
    void step(const Window &x, const Window &history, int d, int n) {
        // Every row except the new sample and the left padding boundary
        // shares its entire receptive field with the preceding window.
        if (n < T) {
            std::memmove(features.data(), features.data()+1, (T-1)*sizeof(Row));
            std::memmove(skips.data(), skips.data()+1, (T-1)*sizeof(Row));
        }
        float input[T*2*C], z[T*2*C], a[T*C], b[T*C];
        for (int i=0; i<n; ++i) {
            const int t = i==n-1 ? T-1 : i;
            for (int j=0; j<C; ++j) {
                input[2*C*i+j] = t<d ? 0 : x[t-d][j];
                input[2*C*i+C+j] = x[t][j];
            }
        }
        taps.apply(input, z, n);
        for (int i=0; i<n*C; ++i) {
            const int idx = i + (i/C)*C;
            a[i] = z[idx];
            b[i] = -z[idx+C];
        }
        const int length = n*C;
        vvtanhf(a, a, &length);
        vvexpf(b, b, &length);
        for (int i=0; i<length; ++i) a[i] /= 1.f + b[i];
        project.apply(a, z, n);
        for (int i=0; i<n; ++i) {
            const int t = i==n-1 ? T-1 : i;
            for (int j=0; j<C; ++j) {
                if (project.out==2*C) features[t][j] = x[t][j]+z[i*2*C+j];
                skips[t][j] = history[t][j]+z[(i+1)*project.out-C+j];
            }
        }
    }
};

struct Sampler {
    Window embedding, x, zeros{};
    Layer layers[6];
    Linear qkv, output, hidden, head;
    bool attention;

    void load() {
        int flag;
        read_exact(&flag, sizeof(int));
        attention = flag;
        read_exact(embedding.data(), sizeof(embedding));
        for (int i=0; i<6; ++i) {
            layers[i].taps.load(2*C, 2*C);
            layers[i].project.load(C, i==5 ? C : 2*C);
        }
        hidden.load(C, C);
        head.load(C, K);
        if (attention) {
            qkv.load(C, 3*C, false);
            output.load(C, C, false);
        }
    }

    void predict(const unsigned char *tokens, bool first, float *logits) {
        for (int t=0; t<T; ++t) x[t] = embedding[tokens[t]];
        for (int i=0; i<6; ++i) {
            const int d = 1<<i;
            // 2*d - 1 affected prefix rows plus one newly appended row.
            layers[i].step(i ? layers[i-1].features : x,
                           i ? layers[i-1].skips : zeros, d,
                           first ? T : (attention ? 2*d : 1));
        }
        const auto &skips = layers[5].skips;
        Row h, temp;
        for (int j=0; j<C; ++j) h[j]=skips.back()[j]/std::sqrt(6.f);
        if (attention) {
            // Only the final query is needed. Its causal mask permits all keys.
            float q[T*3*C], scores[T];
            qkv.apply(skips[0].data(), q, T);
            cblas_sgemv(CblasRowMajor, CblasNoTrans, T, C, 1.f/(6*std::sqrt(float(C))),
                        q+C, 3*C, q+(T-1)*3*C, 1, 0, scores, 1);
            float mx = *std::max_element(scores, scores+T);
            for (float &s : scores) s-=mx;
            vvexpf(scores, scores, &T);
            float total = cblas_sasum(T, scores, 1);
            cblas_sgemv(CblasRowMajor, CblasTrans, T, C, 1.f/(total*std::sqrt(6.f)),
                        q+2*C, 3*C, scores, 1, 0, temp.data(), 1);
            Row extra;
            output.apply(temp.data(), extra.data());
            for (int j=0; j<C; ++j) h[j]+=extra[j];
        }
        for (float &v : h) v=std::max(v,0.f);
        hidden.apply(h.data(), temp.data());
        for (float &v : temp) v=std::max(v,0.f);
        head.apply(temp.data(), logits);
    }
};

int main() {
    static Sampler model;
    model.load();
    int count, check;
    read_exact(&count, sizeof(count));
    read_exact(&check, sizeof(check));
    std::vector<unsigned char> tokens(count+T);
    std::vector<float> uniform(count);
    read_exact(tokens.data(), T);
    read_exact(uniform.data(), count*sizeof(float));
    for (int i=0; i<count; ++i) {
        float logits[K];
        model.predict(tokens.data()+i, i==0, logits);
        if (i<check) fwrite(logits, sizeof(float), K, stdout);
        const float mx = *std::max_element(logits, logits+K);
        for (float &v : logits) v-=mx;
        vvexpf(logits, logits, &K);
        float u = uniform[i]*cblas_sasum(K, logits, 1);
        int k = 0;
        while (k<K-1 && (u-=logits[k])>0) ++k;
        tokens[T+i]=k;
    }
    fwrite(tokens.data()+T, 1, count, stdout);
}
