#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include "knn_kernel.h"


static int64_t min64(int64_t a, int64_t b) { return a < b ? a : b; }








static void run(int use_blas, const double *X, int n, int d, int k, int B,
                int *idx, double *dist2)
{
    knn_init(n, k, idx, dist2);
    for (int64_t qb = 0; qb < n; qb += B) {
        int m = (int)min64(B, n - qb);
        for (int64_t cb = 0; cb < n; cb += B) {
            int c = (int)min64(B, n - cb);
            if (use_blas)
                knn_update_blas(X + qb * d, m, qb, X + cb * d, c, cb, d, k,
                                idx + qb * k, dist2 + qb * k);
            else
                knn_update(X + qb * d, m, qb, X + cb * d, c, cb, d, k,
                           idx + qb * k, dist2 + qb * k);
        }
    }
}

static int check(const char *name, int n, int k,
                 const int *idxA, const double *dA,
                 const int *idxB, const double *dB)
{
    int bad_idx = 0, bad_dist = 0, bad_sorted = 0, bad_self = 0;

    for (int64_t i = 0; i < n; i++) {
        for (int64_t t = 0; t < k; t++) {
            int64_t p = i * k + t;

            double diff = fabs(dA[p] - dB[p]);
            double tol  = 1e-9 * (1.0 + fabs(dB[p]));
            if (diff > tol) bad_dist++;
            if (idxA[p] != idxB[p] && diff > tol) bad_idx++;

            if (t > 0 && dA[p] < dA[p - 1]) bad_sorted++;
            if (idxA[p] == (int)i)          bad_self++;
        }
    }
    printf("%-22s idx diff: %d, dist diff: %d, unsorted: %d, self: %d  -> %s\n",
           name, bad_idx, bad_dist, bad_sorted, bad_self,
           (bad_idx + bad_dist + bad_sorted + bad_self) == 0 ? "OK" : "FAIL");
    return bad_idx + bad_dist + bad_sorted + bad_self;
}



int main(void)
{
    const int n = 1000, d = 8, k = 10, B = 300;

    srand48(12345);
    double *X = malloc((size_t)n * d * sizeof(double));
    for (int64_t t = 0; t < (int64_t)n * d; t++) X[t] = drand48();

    int    *idx0 = malloc((size_t)n * k * sizeof(int));
    double *d0   = malloc((size_t)n * k * sizeof(double));
    int    *idxA = malloc((size_t)n * k * sizeof(int));
    double *dA   = malloc((size_t)n * k * sizeof(double));

    knn_naive(X, n, d, k, idx0, d0);

    int bad = 0;
    run(0, X, n, d, k, n, idxA, dA);  bad += check("A: loops, 1 block", n, k, idxA, dA, idx0, d0);
    run(0, X, n, d, k, B, idxA, dA);  bad += check("B: loops, blocks",  n, k, idxA, dA, idx0, d0);
    run(1, X, n, d, k, n, idxA, dA);  bad += check("C: BLAS, 1 block",  n, k, idxA, dA, idx0, d0);
    run(1, X, n, d, k, B, idxA, dA);  bad += check("D: BLAS, blocks",   n, k, idxA, dA, idx0, d0);

    free(X); free(idx0); free(d0); free(idxA); free(dA);
    return bad != 0;
}