#include <stdint.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <cblas.h>
#include "knn_kernel.h"

#ifndef BQ
#define BQ 512
#endif
#ifndef BC
#define BC 512
#endif

static int64_t min64(int64_t a, int64_t b) { return a < b ? a : b; }

static inline double squared_distance(const double *a, const double *b, int d) {
    double sum = 0.0;
    for (int m = 0; m < d; m++) {
        double diff = a[m] - b[m];
        sum += diff * diff;
    }
    return sum;
}


static void sq_norms(const double *P, int cnt, int d, double *out) {
    for (int64_t i = 0; i < cnt; i++) {
        const double *p = P + i * (int64_t)d;
        double s = 0.0;
        for (int t = 0; t < d; t++) s += p[t] * p[t];
        out[i] = s;
    }
}


void knn_init(int m, int k, int *idx, double *dist2) {  // γεμίζει -1 / DBL_MAX
for (int64_t i = 0; i < m; i++) {
        int    *ri = idx   + i * k;    
        double *rd = dist2 + i * k;

        for(int64_t t=0; t<k; t++){
            ri[t]=-1;
            rd[t]=DBL_MAX;
        }
    }
}

void knn_update(const double *Q, int m, int64_t qbase,  
                const double *C, int c, int64_t cbase,   
                int d, int k,
                int *idx, double *dist2)  {              
 for (int64_t i = 0; i < m; i++) {
        int    *ri = idx   + i * k;
        double *rd = dist2 + i * k;
        const double *xi = Q + i * (int64_t)d;

        for (int64_t j = 0; j < c; j++) {
            if (qbase + i == cbase + j) continue;
            
            const double *xj = C + j * (int64_t)d;
            double dis = squared_distance(xi, xj, d);
            
            
            if (dis < rd[k - 1]) {
                int pos = k - 1;
                while (pos > 0 && dis < rd[pos - 1]) {
                    rd[pos] = rd[pos - 1];
                    ri[pos] = ri[pos - 1];
                    pos--;
                }
                rd[pos] = dis;
                ri[pos] = (int)(cbase + j);
            }
        }
    }
}

void knn_naive(const double *X, int n, int d, int k, int *idx, double *dist2)
{
    knn_init(n, k, idx, dist2);
    knn_update(X, n, 0, X, n, 0, d, k, idx, dist2);
}

void knn_update_blas(const double *Q, int m, int64_t qbase,
                     const double *C, int c, int64_t cbase,
                     int d, int k, int *idx, double *dist2)
{
    double *nq = malloc((size_t)m * sizeof(double));
    double *nc = malloc((size_t)c * sizeof(double));
    double *G  = malloc((size_t)BQ * BC * sizeof(double));  
    sq_norms(Q, m, d, nq);
    sq_norms(C, c, d, nc);

    for (int64_t i0 = 0; i0 < m; i0 += BQ) {
        int mb = (int)min64(BQ, m - i0);
        for (int64_t j0 = 0; j0 < c; j0 += BC) {
            int cb = (int)min64(BC, c - j0);

          
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        mb, cb, d, -2.0,
                        Q + i0 * d, d,
                        C + j0 * d, d,
                        0.0, G, cb);

            for (int i = 0; i < mb; i++) {
                int    *ri = idx   + (i0 + i) * k;
                double *rd = dist2 + (i0 + i) * k;

                for (int j = 0; j < cb; j++) {
                    if (qbase + i0 + i == cbase + j0 + j) continue;

                    double dis = nq[i0 + i] + nc[j0 + j] + G[(int64_t)i * cb + j];
                    if (dis < 0.0) dis = 0.0;

                    if (dis < rd[k - 1]) {
                        int pos = k - 1;
                        while (pos > 0 && dis < rd[pos - 1]) {
                            rd[pos] = rd[pos - 1];
                            ri[pos] = ri[pos - 1];
                            pos--;
                        }
                        rd[pos] = dis;
                        ri[pos] = (int)(cbase + j0 + j);
                    }
                }
            }
        }
    }
    free(nq); free(nc); free(G);
}


