#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>


static inline double squared_distance(const double *a, const double *b, int d) {
    double sum = 0.0;
    for (int m = 0; m < d; m++) {
        double diff = a[m] - b[m];
        sum += diff * diff;
    }
    return sum;
}




void knn_naive(const double *X, int n, int d, int k,
               int *idx, double *dist2) {
for (int64_t i = 0; i < n; i++) {
        int    *ri = idx   + i * k;    
        double *rd = dist2 + i * k;

        for(int64_t t=0; t<k; t++){
            ri[t]=-1;
            rd[t]=DBL_MAX;
        }
 const double *xi = &X[i * (int64_t)d];

       
        for (int64_t j = 0; j < n; j++) {
            if (j == i) continue;

            const double *xj = &X[j * (int64_t)d];
            double dis = squared_distance(xi, xj, d);

            if (dis < rd[k - 1]) {
                int pos = k - 1;
                while (pos > 0 && dis < rd[pos - 1]) {
                    rd[pos] = rd[pos - 1];
                    ri[pos] = ri[pos - 1];
                    pos--;
                }
                rd[pos] = dis;
                ri[pos] = (int)j;
            }
        }
    }
}


int main(){

int n=6, k=2, d=2;



    double X[12] = {
        0.0, 0.0,  
        1.0, 0.0,   
        0.0, 2.0,   
        3.0, 0.0,   
        5.0, 5.0,   
        6.0, 5.0    
    };


int idx[6 * 2];
double dist2[6 * 2];
knn_naive(X, n, d, k, idx, dist2);

for(int64_t i= 0; i<n; i++){
    for(int64_t j=0; j<k; j++){
    printf("neighbours:%d, dist2: %f ",idx[i * k + j],dist2[i * k + j]);
}
printf("\n");

}

return 0;



}