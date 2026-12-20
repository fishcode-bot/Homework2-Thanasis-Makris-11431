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

static void ring(int mode, int r, int p, int d, int k,
                 const int64_t *cnt, const int64_t *start,
                 const double *Q, double *cur, double *nxt,
                 int *idx, double *dist2,
                 double *t_comp, double *t_wait)
{
    int right = (r + 1) % p, left = (r - 1 + p) % p;
    *t_comp = 0.0; *t_wait = 0.0;

    memcpy(cur, Q, (size_t)cnt[r] * d * sizeof(double));  
    knn_init((int)cnt[r], k, idx, dist2);

    MPI_Request reqs[2];
    for (int s = 0; s < p; s++) {
        int b      = (r - s + p) % p;
        int b_next = (r - s - 1 + p) % p;
        int more   = (s < p - 1);

        if (mode == 1 && more) {                  
            MPI_Irecv(nxt, (int)(cnt[b_next] * d), MPI_DOUBLE, left,  0, MPI_COMM_WORLD, &reqs[0]);
            MPI_Isend(cur, (int)(cnt[b] * d),      MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &reqs[1]);
        }

        double t0 = MPI_Wtime();
        knn_update_blas(Q, (int)cnt[r], start[r],
                        cur, (int)cnt[b], start[b], d, k, idx, dist2);
        *t_comp += MPI_Wtime() - t0;

        if (more) {
            double t1 = MPI_Wtime();
            if (mode == 1)
                MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);  
            else
                MPI_Sendrecv(cur, (int)(cnt[b] * d),      MPI_DOUBLE, right, 0,
                             nxt, (int)(cnt[b_next] * d), MPI_DOUBLE, left,  0,
                             MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            *t_wait += MPI_Wtime() - t1;

            double *tmp = cur; cur = nxt; nxt = tmp;         
        }
    }
}
static void ring_sym(int r, int p, int d, int k, int64_t n,
                     const int64_t *cnt, const int64_t *start,
                     const double *Q, double *cur, double *nxt,
                     int *gidx, double *gdist,
                     double *t_comp, double *t_wait)
{
    int right = (r + 1) % p, left = (r - 1 + p) % p;
    int steps = p / 2;                    
    *t_comp = 0.0; *t_wait = 0.0;

    memcpy(cur, Q, (size_t)cnt[r] * d * sizeof(double));
    knn_init((int)n, k, gidx, gdist);    

    MPI_Request reqs[2];
    for (int s = 0; s <= steps; s++) {
        int b      = (r - s + p) % p;
        int b_next = (r - s - 1 + p) % p;
        int more   = (s < steps);

        if (more) {                          
            MPI_Irecv(nxt, (int)(cnt[b_next] * d), MPI_DOUBLE, left,  0, MPI_COMM_WORLD, &reqs[0]);
            MPI_Isend(cur, (int)(cnt[b] * d),      MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &reqs[1]);
        }

     
        int compute = 1;
        if (s > 0 && p % 2 == 0 && s == p / 2) compute = (r < p / 2);

        if (compute) {
            double t0 = MPI_Wtime();
            knn_update_sym(Q, (int)cnt[r], start[r], cur, (int)cnt[b], start[b],
                           d, k, (s == 0), gidx, gdist);
            *t_comp += MPI_Wtime() - t0;
        }

        if (more) {
            double t1 = MPI_Wtime();
            MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);
            *t_wait += MPI_Wtime() - t1;
            double *tmp = cur; cur = nxt; nxt = tmp;
        }
    }
}
static int g_k;  


static void merge_lists(void *in, void *inout, int *len, MPI_Datatype *dt)
{
    (void)dt;
    const int k = g_k;
    const double *a = (const double *)in;
    double *b = (double *)inout;

    for (int l = 0; l < *len; l++) {
        const double *A = a + (size_t)l * 2 * k;
        double       *B = b + (size_t)l * 2 * k;
        double tmp[2 * k];
        int i = 0, j = 0;
        for (int t = 0; t < k; t++) {       
            if (A[2 * i] <= B[2 * j]) { tmp[2*t] = A[2*i]; tmp[2*t+1] = A[2*i+1]; i++; }
            else                      { tmp[2*t] = B[2*j]; tmp[2*t+1] = B[2*j+1]; j++; }
        }
        memcpy(B, tmp, (size_t)2 * k * sizeof(double));
    }
}


static void reduce_lists(int64_t n, int k, int r, int *gidx, double *gdist)
{
    g_k = k;
    MPI_Datatype listtype;
    MPI_Type_contiguous(2 * k, MPI_DOUBLE, &listtype);
    MPI_Type_commit(&listtype);
    MPI_Op op;
    MPI_Op_create(merge_lists, 1, &op);         

    const int CH = 4096;                        
    double *sb = malloc((size_t)CH * 2 * k * sizeof(double));
    double *rb = (r == 0) ? malloc((size_t)CH * 2 * k * sizeof(double)) : NULL;

    for (int64_t c0 = 0; c0 < n; c0 += CH) {
        int len = (int)((n - c0 < CH) ? (n - c0) : CH);
        for (int64_t q = 0; q < (int64_t)len * k; q++) {       
            sb[2 * q]     = gdist[c0 * k + q];
            sb[2 * q + 1] = (double)gidx[c0 * k + q];
        }
        MPI_Reduce(sb, rb, len, listtype, op, 0, MPI_COMM_WORLD);
        if (r == 0)
            for (int64_t q = 0; q < (int64_t)len * k; q++) {   
                gdist[c0 * k + q] = rb[2 * q];
                gidx[c0 * k + q]  = (int)rb[2 * q + 1];
            }
    }
    free(sb); free(rb);
    MPI_Op_free(&op);
    MPI_Type_free(&listtype);
}


static void merge_rows(int m, int k, int *idx, double *dist,
                       const int *idx_b, const double *dist_b)
{
    int    *ti = malloc((size_t)k * sizeof(int));
    double *td = malloc((size_t)k * sizeof(double));
    for (int64_t l = 0; l < m; l++) {
        int          *ia = idx  + l * k;   double       *da = dist   + l * k;
        const int    *ib = idx_b + l * k;  const double *db = dist_b + l * k;
        int a = 0, b = 0;
        for (int t = 0; t < k; t++) {
            if (da[a] <= db[b]) { td[t] = da[a]; ti[t] = ia[a]; a++; }
            else                { td[t] = db[b]; ti[t] = ib[b]; b++; }
        }
        memcpy(ia, ti, (size_t)k * sizeof(int));
        memcpy(da, td, (size_t)k * sizeof(double));
    }
    free(ti); free(td);
}

static void ring_part3(int r, int p, int d, int k,
                       const int64_t *cnt, const int64_t *start,
                       const double *Q, double *cur, double *nxt,
                       int *idx, double *dist2,           
                       int *cidx, double *cdist,              
                       int *nidx, double *ndist,              
                       double *t_comp, double *t_wait)
{
    int right = (r + 1) % p, left = (r - 1 + p) % p, S = p / 2;
    int m = (int)cnt[r];
    *t_comp = 0.0; *t_wait = 0.0;

    memcpy(cur, Q, (size_t)m * d * sizeof(double));
    knn_init(m, k, idx,  dist2);
    knn_init(m, k, cidx, cdist);

    MPI_Request reqs[2];
    for (int s = 0; s <= S; s++) {
        int b = (r - s + p) % p, bn = (r - s - 1 + p) % p, more = (s < S);

        if (more) {   
            MPI_Irecv(nxt, (int)(cnt[bn] * d), MPI_DOUBLE, left,  0, MPI_COMM_WORLD, &reqs[0]);
            MPI_Isend(cur, (int)(cnt[b]  * d), MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &reqs[1]);
        }

        int compute = 1;
        if (s > 0 && p % 2 == 0 && s == p / 2) compute = (r < p / 2);
        if (compute) {
            double t0 = MPI_Wtime();
            knn_update_sym2(Q, m, start[r], cur, (int)cnt[b], start[b], d, k, (s == 0),
                            idx, dist2, cidx, cdist);
            *t_comp += MPI_Wtime() - t0;
        }

        if (more) {
            double t1 = MPI_Wtime();
            MPI_Waitall(2, reqs, MPI_STATUSES_IGNORE);
        
            MPI_Sendrecv(cdist, (int)(cnt[b]  * k), MPI_DOUBLE, right, 1,
                         ndist, (int)(cnt[bn] * k), MPI_DOUBLE, left,  1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Sendrecv(cidx,  (int)(cnt[b]  * k), MPI_INT,    right, 2,
                         nidx,  (int)(cnt[bn] * k), MPI_INT,    left,  2, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            *t_wait += MPI_Wtime() - t1;

            double *tp = cur;   cur   = nxt;   nxt   = tp;
            int    *ti = cidx;  cidx  = nidx;  nidx  = ti;
            double *td = cdist; cdist = ndist; ndist = td;
        }
    }

    int bS = (r - S + p) % p, src = (r + S) % p;  
    if (S > 0) {
        MPI_Sendrecv(cdist, (int)(cnt[bS] * k), MPI_DOUBLE, bS, 3,
                     ndist, (int)(cnt[r]  * k), MPI_DOUBLE, src, 3, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Sendrecv(cidx,  (int)(cnt[bS] * k), MPI_INT,    bS, 4,
                     nidx,  (int)(cnt[r]  * k), MPI_INT,    src, 4, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        merge_rows(m, k, idx, dist2, nidx, ndist);
    } else {
        merge_rows(m, k, idx, dist2, cidx, cdist);   
    }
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
    for (int b = 0; b < p; b++) { cnt[b] = part_cnt(n, p, b); start[b] = part_start(n, p, b); }
    int64_t maxcnt = (n + p - 1) / p;

    int    *cidx  = malloc((size_t)maxcnt * k * sizeof(int));
    int    *nidx  = malloc((size_t)maxcnt * k * sizeof(int));
    double *cdist = malloc((size_t)maxcnt * k * sizeof(double));
    double *ndist = malloc((size_t)maxcnt * k * sizeof(double));

    double *Q     = malloc((size_t)cnt[r] * d * sizeof(double));
    double *cur   = malloc((size_t)maxcnt * d * sizeof(double));
    double *nxt   = malloc((size_t)maxcnt * d * sizeof(double));
    int    *idx   = malloc((size_t)cnt[r] * k * sizeof(int));
    double *dist2 = malloc((size_t)cnt[r] * k * sizeof(double));
    generate_points(Q, cnt[r], d, start[r], 12345);

    int *rcounts = malloc(p * sizeof(int));
    int *displs  = malloc(p * sizeof(int));
    for (int b = 0; b < p; b++) { rcounts[b] = (int)(cnt[b] * k); displs[b] = (int)(start[b] * k); }

    int *all_idx = NULL, *idx0 = NULL;
    double *all_d = NULL, *d0 = NULL;
    if (r == 0) {
        double *X = malloc((size_t)n * d * sizeof(double));
        idx0 = malloc((size_t)n * k * sizeof(int));
        d0   = malloc((size_t)n * k * sizeof(double));
        all_idx = malloc((size_t)n * k * sizeof(int));
        all_d   = malloc((size_t)n * k * sizeof(double));
        generate_points(X, n, d, 0, 12345);
        knn_naive(X, n, d, k, idx0, d0);
        free(X);
    }

    int bad = 0;
    for (int mode = 0; mode <= 1; mode++) {
        double t_comp, t_wait;
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        ring(mode, r, p, d, k, cnt, start, Q, cur, nxt, idx, dist2, &t_comp, &t_wait);
        double t_tot = MPI_Wtime() - t0;

        double mx[3] = {t_comp, t_wait, t_tot}, g[3];
        MPI_Reduce(mx, g, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

        MPI_Gatherv(idx,   (int)(cnt[r] * k), MPI_INT,
                    all_idx, rcounts, displs, MPI_INT,    0, MPI_COMM_WORLD);
        MPI_Gatherv(dist2, (int)(cnt[r] * k), MPI_DOUBLE,
                    all_d,   rcounts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (r == 0) {
            printf("mode=%d p=%d  comp=%.4f  wait=%.4f  total=%.4f s\n", mode, p, g[0], g[1], g[2]);
            char name[64];
            snprintf(name, sizeof name, "mode=%d, p=%d", mode, p);
            bad += check(name, n, k, all_idx, all_d, idx0, d0);
        }
    }
int    *gidx  = malloc((size_t)n * k * sizeof(int));
double *gdist = malloc((size_t)n * k * sizeof(double));

double t_comp, t_wait;
MPI_Barrier(MPI_COMM_WORLD);
double t0 = MPI_Wtime();
ring_sym(r, p, d, k, n, cnt, start, Q, cur, nxt, gidx, gdist, &t_comp, &t_wait);
double t_ring = MPI_Wtime() - t0;
reduce_lists(n, k, r, gidx, gdist);
double t_tot = MPI_Wtime() - t0;

if (r == 0) {
    printf("sym p=%d  ring=%.4f  total(with merge)=%.4f s\n", p, t_ring, t_tot);
    bad += check("symmetric", n, k, gidx, gdist, idx0, d0);   // ΔΕΝ χρειάζεται Gatherv
}
{
    double tc, tw;
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    ring_part3(r, p, d, k, cnt, start, Q, cur, nxt, idx, dist2, cidx, cdist, nidx, ndist, &tc, &tw);
    double tt = MPI_Wtime() - t0;
    double mx[3] = {tc, tw, tt}, g[3];
    MPI_Reduce(mx, g, 3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    MPI_Gatherv(idx,   (int)(cnt[r] * k), MPI_INT,
                all_idx, rcounts, displs, MPI_INT,    0, MPI_COMM_WORLD);
    MPI_Gatherv(dist2, (int)(cnt[r] * k), MPI_DOUBLE,
                all_d,   rcounts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (r == 0) {
        printf("part3 p=%d  comp=%.4f  wait=%.4f  total=%.4f s\n", p, g[0], g[1], g[2]);
        bad += check("part3", n, k, all_idx, all_d, idx0, d0);
    }
}
free(gidx); free(gdist);free(cidx); free(nidx); free(cdist); free(ndist);

    if (r == 0) { free(idx0); free(d0); free(all_idx); free(all_d); }
    free(rcounts); free(displs);
    free(cnt); free(start); free(Q); free(cur); free(nxt); free(idx); free(dist2);
    MPI_Finalize();
    return bad != 0;
}