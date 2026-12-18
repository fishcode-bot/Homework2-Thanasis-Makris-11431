#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mpi.h>
#include "knn_kernel.h"

static inline int64_t part_start(int64_t n, int p, int b) { return n * b / p; }
static inline int64_t part_cnt(int64_t n, int p, int b)   { return part_start(n, p, b + 1) - part_start(n, p, b); }

static void generate_points(double *Q, int64_t cnt, int d, int64_t offset, long seed_base) {
    for (int64_t i = 0; i < cnt; i++) {
        srand48(seed_base + (long)(offset + i));
        for (int j = 0; j < d; j++) Q[i * d + j] = drand48();
    }
}
static int check(const char *name, int n, int k,
                 const int *idxA, const double *dA,
                 const int *idxB, const double *dB)
{
    int bad_idx = 0, bad_dist = 0, bad_sorted = 0, bad_self = 0;
    for (int64_t i = 0; i < n; i++) {
        for (int64_t t = 0; t < k; t++) {
            int64_t q = i * k + t;
            double diff = fabs(dA[q] - dB[q]);
            double tol  = 1e-9 * (1.0 + fabs(dB[q]));
            if (diff > tol) bad_dist++;
            if (idxA[q] != idxB[q] && diff > tol) bad_idx++;
            if (t > 0 && dA[q] < dA[q - 1]) bad_sorted++;
            if (idxA[q] == (int)i)          bad_self++;
        }
    }
    int bad = bad_idx + bad_dist + bad_sorted + bad_self;
    printf("%-22s idx diff: %d, dist diff: %d, unsorted: %d, self: %d  -> %s\n",
           name, bad_idx, bad_dist, bad_sorted, bad_self, bad == 0 ? "OK" : "FAIL");
    return bad;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int r, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    const int n = 1000, d = 8, k = 10;

    
    int64_t *cnt   = malloc(p * sizeof(int64_t));
    int64_t *start = malloc(p * sizeof(int64_t));
    for (int b = 0; b < p; b++) {
    cnt[b]   = part_cnt(n, p, b);
    start[b] = part_start(n, p, b);
}
    int64_t maxcnt = (n + p - 1) / p;

   
    double *Q    = malloc( cnt[r] * d * sizeof(doubles) );
    double *cur  = malloc( maxcnt * d * sizeof(doubles) );
    double *nxt  = malloc( maxcnt * d * sizeof(doubles) );
    int    *idx  = malloc( cnt[r] * k * sizeof(ints ));
    double *dist2 = malloc( cnt[r] * k * sizeof(doubles) );
    generate_points(Q, cnt[r], d, start[r], 12345);
    memcpy(cur, Q,  cnt[r] * d * sizeof(double) );

   int right = (r + 1) % p, left = (r - 1 + p) % p;

knn_init((int)cnt[r], k, idx, dist2);
for (int s = 0; s < p; s++) {
    int b = (r - s + p) % p;                 
    knn_update_blas(Q, (int)cnt[r], start[r],
                    cur, (int)cnt[b], start[b],
                    d, k, idx, dist2);

    if (s < p - 1) {
        int b_next = (r - s - 1 + p) % p;
        MPI_Sendrecv(cur, (int)(cnt[b] * d),      MPI_DOUBLE, right, 0,
                     nxt, (int)(cnt[b_next] * d), MPI_DOUBLE, left,  0,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        double *tmp = cur; cur = nxt; nxt = tmp;  
    }
}
  
    int *rcounts = malloc(p * sizeof(int));
    int *displs  = malloc(p * sizeof(int));
    for (int b = 0; b < p; b++) {
        rcounts[b] = (int)(cnt[b] * k);    
        displs[b]  = (int)(start[b] * k);   
    }
    int    *all_idx = NULL;
    double *all_d   = NULL;
    if (r == 0) {
        all_idx = malloc((size_t)n * k * sizeof(int));
        all_d   = malloc((size_t)n * k * sizeof(double));
    }
    MPI_Gatherv(idx,   (int)(cnt[r] * k), MPI_INT,
                all_idx, rcounts, displs, MPI_INT,    0, MPI_COMM_WORLD);
    MPI_Gatherv(dist2, (int)(cnt[r] * k), MPI_DOUBLE,
                all_d,   rcounts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    int bad = 0;
    if (r == 0) {
     
        double *X    = malloc((size_t)n * d * sizeof(double));
        int    *idx0 = malloc((size_t)n * k * sizeof(int));
        double *d0   = malloc((size_t)n * k * sizeof(double));
        generate_points(X, n, d, 0, 12345);
        knn_naive(X, n, d, k, idx0, d0);

        char name[64];
        snprintf(name, sizeof name, "MPI ring, p=%d", p);
        bad = check(name, n, k, all_idx, all_d, idx0, d0);

        free(X); free(idx0); free(d0); free(all_idx); free(all_d);
    }
    free(rcounts); free(displs);



    free(cnt); free(start); free(Q); free(cur); free(nxt); free(idx); free(dist2);
    MPI_Finalize();
    return 0;
}
