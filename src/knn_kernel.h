#ifndef KNN_KERNEL_H
#define KNN_KERNEL_H

#include <stdint.h>

void knn_naive(const double *X, int n, int d, int k, int *idx, double *dist2);
void knn_init(int m, int k, int *idx, double *dist2);
void knn_update(const double *Q, int m, int64_t qbase,
                const double *C, int c, int64_t cbase,
                int d, int k, int *idx, double *dist2);
void knn_update_blas(const double *Q, int m, int64_t qbase,
                     const double *C, int c, int64_t cbase,
                     int d, int k, int *idx, double *dist2);
void knn_update_sym(const double *Q, int m, int64_t qbase,
                    const double *C, int c, int64_t cbase,
                    int d, int k, int same_block, int *gidx, double *gdist);
void knn_update_sym2(const double *Q, int m, int64_t qbase,
                     const double *C, int c, int64_t cbase,
                     int d, int k, int same_block,
                     int *qidx, double *qdist, int *cidx, double *cdist);
#endif