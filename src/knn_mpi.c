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


static void reduce_lists_owner(int p, int r, int k,
                               const int64_t *cnt, const int64_t *start,
                               const int *gidx, const double *gdist,
                               int *idx, double *dist2)
{
    g_k = k;
    MPI_Datatype lt;
    MPI_Type_contiguous(2 * k, MPI_DOUBLE, &lt);
    MPI_Type_commit(&lt);
    MPI_Op op;
    MPI_Op_create(merge_lists, 1, &op);

    const int CH = 4096;
    double *sb = malloc((size_t)CH * 2 * k * sizeof(double));
    double *rb = malloc((size_t)CH * 2 * k * sizeof(double));

    for (int b = 0; b < p; b++) {                       
        for (int64_t c0 = 0; c0 < cnt[b]; c0 += CH) {
            int len = (int)((cnt[b] - c0 < CH) ? (cnt[b] - c0) : CH);
            int64_t row0 = start[b] + c0;              
            for (int64_t q = 0; q < (int64_t)len * k; q++) {
                sb[2 * q]     = gdist[row0 * k + q];
                sb[2 * q + 1] = (double)gidx[row0 * k + q];
            }
            MPI_Reduce(sb, rb, len, lt, op, b, MPI_COMM_WORLD);
            if (r == b)
                for (int64_t q = 0; q < (int64_t)len * k; q++) {
                    dist2[c0 * k + q] = rb[2 * q];
                    idx[c0 * k + q]   = (int)rb[2 * q + 1];
                }
        }
    }
    free(sb); free(rb);
    MPI_Op_free(&op);
    MPI_Type_free(&lt);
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

    int64_t mc = 0;                                           
    for (int b = 0; b < p; b++) if (cnt[b] > mc) mc = cnt[b];
    int    *fidx  = malloc((size_t)mc * k * sizeof(int));   
    double *fdist = malloc((size_t)mc * k * sizeof(double));

    memcpy(cur, Q, (size_t)m * d * sizeof(double));
    knn_init(m, k, idx,  dist2);
    knn_init(m, k, cidx, cdist);                            

    MPI_Request rq[6];                                        
    for (int i = 0; i < 6; i++) rq[i] = MPI_REQUEST_NULL;

    for (int s = 0; s <= S; s++) {
        int b = (r - s + p) % p, bn = (r - s - 1 + p) % p, more = (s < S);

        if (more) {                                          
            MPI_Irecv(nxt, (int)(cnt[bn] * d), MPI_DOUBLE, left,  0, MPI_COMM_WORLD, &rq[0]);
            MPI_Isend(cur, (int)(cnt[b]  * d), MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &rq[1]);
        }

        knn_init((int)cnt[b], k, fidx, fdist);              
        int compute = 1;
        if (s > 0 && p % 2 == 0 && s == p / 2) compute = (r < p / 2);
        if (compute) {
            double t0 = MPI_Wtime();
            knn_update_sym2(Q, m, start[r], cur, (int)cnt[b], start[b], d, k, (s == 0),
                            idx, dist2, fidx, fdist);
            *t_comp += MPI_Wtime() - t0;
        }

        double t1 = MPI_Wtime();                             
        MPI_Waitall(6, rq, MPI_STATUSES_IGNORE);
        *t_wait += MPI_Wtime() - t1;

        merge_rows((int)cnt[b], k, cidx, cdist, fidx, fdist); 

        if (more) {                                          
            MPI_Isend(cdist, (int)(cnt[b]  * k), MPI_DOUBLE, right, 1, MPI_COMM_WORLD, &rq[2]);
            MPI_Isend(cidx,  (int)(cnt[b]  * k), MPI_INT,    right, 2, MPI_COMM_WORLD, &rq[3]);
            MPI_Irecv(ndist, (int)(cnt[bn] * k), MPI_DOUBLE, left,  1, MPI_COMM_WORLD, &rq[4]);
            MPI_Irecv(nidx,  (int)(cnt[bn] * k), MPI_INT,    left,  2, MPI_COMM_WORLD, &rq[5]);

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
    free(fidx); free(fdist);
}

#ifdef HAVE_MATIO
#include "knnio.h"
#endif

int main(int argc, char **argv)
{
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    int r, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    if (argc < 3) {
        if (r == 0) fprintf(stderr, "usage: %s <test|mnist|sift1m|gist1m|personal> <1|2|3> [aem]\n", argv[0]);
        MPI_Finalize(); return 2;
    }
    const char *data = argv[1];
    const int part = atoi(argv[2]);
    const uint64_t aem = (argc > 3) ? strtoull(argv[3], NULL, 10) : 0;
    const int k = 10;
    const int is_test = (strcmp(data, "test") == 0);
    (void)aem;
    
    int64_t n = 0, d = 0, first = 0, m = 0;
    double *Q = NULL;
    if (is_test) {
        n = 1000; d = 8;
        first = part_start(n, p, r); m = part_cnt(n, p, r);
        Q = malloc((size_t)m * d * sizeof(double));
        generate_points(Q, m, (int)d, first, 12345);
    }
#ifdef HAVE_MATIO
    else if (strcmp(data, "personal") == 0) {
        n = 1 << 19; d = 64;
        first = part_start(n, p, r); m = part_cnt(n, p, r);
        Q = personal_share(aem, n, d, first, m);
    } else {
        char path[512];
        snprintf(path, sizeof path, "/mnt/apps/share/pds-data/%s.mat", data);
        if (read_share(path, r, p, &n, &d, &first, &m, &Q)) MPI_Abort(MPI_COMM_WORLD, 1);
    }
#else
    else { if (r == 0) fprintf(stderr, "built without matio: only 'test'\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
#endif

    int64_t *cnt   = malloc(p * sizeof(int64_t));
    int64_t *start = malloc(p * sizeof(int64_t));
    for (int b = 0; b < p; b++) { cnt[b] = part_cnt(n, p, b); start[b] = part_start(n, p, b); }
    int64_t maxcnt = (n + p - 1) / p;

  
    double *cur = malloc((size_t)maxcnt * d * sizeof(double));
    double *nxt = malloc((size_t)maxcnt * d * sizeof(double));
    int    *idx = malloc((size_t)m * k * sizeof(int));
    double *dist2 = malloc((size_t)m * k * sizeof(double));
    int *gidx = NULL, *cidx = NULL, *nidx = NULL;
    double *gdist = NULL, *cdist = NULL, *ndist = NULL;
    if (part == 2) {
        gidx  = malloc((size_t)n * k * sizeof(int));
        gdist = malloc((size_t)n * k * sizeof(double));
    } else if (part == 3) {
        cidx  = malloc((size_t)maxcnt * k * sizeof(int));    nidx  = malloc((size_t)maxcnt * k * sizeof(int));
        cdist = malloc((size_t)maxcnt * k * sizeof(double)); ndist = malloc((size_t)maxcnt * k * sizeof(double));
    }

    
    double tc = 0, tw = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    if (part == 1)      ring(1, r, p, (int)d, k, cnt, start, Q, cur, nxt, idx, dist2, &tc, &tw);
    else if (part == 2) { ring_sym(r, p, (int)d, k, n, cnt, start, Q, cur, nxt, gidx, gdist, &tc, &tw);
                          reduce_lists_owner(p, r, k, cnt, start, gidx, gdist, idx, dist2); }
    else                ring_part3(r, p, (int)d, k, cnt, start, Q, cur, nxt, idx, dist2,
                                   cidx, cdist, nidx, ndist, &tc, &tw);
    double mine = MPI_Wtime() - t0, total;
    MPI_Reduce(&mine, &total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // 4. συλλογή στο rank 0
    int *rc = malloc(p * sizeof(int)), *dp = malloc(p * sizeof(int));
    for (int b = 0; b < p; b++) { rc[b] = (int)(cnt[b] * k); dp[b] = (int)(start[b] * k); }
    int bad = 0;

    if (is_test) {                                          
        int *all_idx = NULL, *idx0 = NULL; double *all_d = NULL, *d0 = NULL;
        if (r == 0) {
            all_idx = malloc((size_t)n * k * sizeof(int));    all_d = malloc((size_t)n * k * sizeof(double));
            idx0    = malloc((size_t)n * k * sizeof(int));    d0    = malloc((size_t)n * k * sizeof(double));
            double *X = malloc((size_t)n * d * sizeof(double));
            generate_points(X, n, (int)d, 0, 12345);
            knn_naive(X, (int)n, (int)d, k, idx0, d0);
            free(X);
        }
        MPI_Gatherv(idx,   (int)(m * k), MPI_INT,    all_idx, rc, dp, MPI_INT,    0, MPI_COMM_WORLD);
        MPI_Gatherv(dist2, (int)(m * k), MPI_DOUBLE, all_d,   rc, dp, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (r == 0) {
            char name[64]; snprintf(name, sizeof name, "part %d, p=%d", part, p);
            bad = check(name, (int)n, k, all_idx, all_d, idx0, d0);
            free(all_idx); free(all_d); free(idx0); free(d0);
        }
    }
#ifdef HAVE_MATIO
    else {                                               
        int64_t *li = malloc((size_t)m * k * sizeof(int64_t));
        double  *ld = malloc((size_t)m * k * sizeof(double));
        for (int64_t t = 0; t < m * k; t++) { li[t] = idx[t]; ld[t] = sqrt(dist2[t]); }
        int64_t *I = NULL; double *D = NULL;
        if (r == 0) { I = malloc((size_t)n * k * sizeof(int64_t)); D = malloc((size_t)n * k * sizeof(double)); }
        MPI_Gatherv(li, (int)(m * k), MPI_INT64_T, I, rc, dp, MPI_INT64_T, 0, MPI_COMM_WORLD);
        MPI_Gatherv(ld, (int)(m * k), MPI_DOUBLE,  D, rc, dp, MPI_DOUBLE,  0, MPI_COMM_WORLD);
        if (r == 0) {
            char file[512];
            if (strcmp(data, "personal") == 0) snprintf(file, sizeof file, "knn-personal.mat");
            else { const char *sc = getenv("SCRATCH"); snprintf(file, sizeof file, "%s/knn-%s-%d.mat", sc ? sc : ".", data, part); }
            if (write_knn(file, n, k, I, D)) bad = 1;
            free(I); free(D);
        }
        free(li); free(ld);
    }
#endif

    if (r == 0) {
        const char *job = getenv("SLURM_JOB_ID"), *step = getenv("SLURM_STEP_ID"), *th = getenv("MPIR_CVAR_ASYNC_PROGRESS");
        printf("%s,%s,%s,%d,%d,%d,%.3f\n", job ? job : "0", step ? step : "0", data, part, p, th ? atoi(th) : 0, total);
        FILE *f = fopen("times.csv", "a");
        if (f) { fprintf(f, "%s,%s,%s,%d,%d,%d,%.3f\n", job ? job : "0", step ? step : "0", data, part, p, th ? atoi(th) : 0, total); fclose(f); }
    }

    free(rc); free(dp); free(cnt); free(start); free(Q); free(cur); free(nxt); free(idx); free(dist2);
    free(gidx); free(gdist); free(cidx); free(nidx); free(cdist); free(ndist);
    MPI_Finalize();
    return bad != 0;
}