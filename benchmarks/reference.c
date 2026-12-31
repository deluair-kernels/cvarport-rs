#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { BLOCK = 32, WINDOW = 252 };
static int descending(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) - (x > y);
}

/* Partition before sorting so refills only order the retained tail. */
static void refill(double *s, const double *loss, int keep) {
    memcpy(s, loss, WINDOW*sizeof(double));
    int lo = 0, hi = WINDOW - 1;
    while (lo < hi && keep < WINDOW) {
        double pivot = s[(lo + hi)/2];
        int i = lo, j = hi;
        while (i <= j) {
            while (s[i] > pivot) ++i;
            while (s[j] < pivot) --j;
            if (i <= j) {
                double t = s[i];
                s[i++] = s[j];
                s[j--] = t;
            }
        }
        if (keep-1 <= j) hi = j;
        else if (keep-1 >= i) lo = i;
        else break;
    }
    qsort(s, keep, sizeof(double), descending);
}

static size_t position(const double *s, size_t size, double v) {
    size_t lo = 0, hi = size;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (s[mid] > v) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static void rolling(size_t n, size_t m, const double *a, const double *w,
                    double *loss, double *out, double alpha) {
    for (size_t i = 0; i < n; i += BLOCK) {
        double sums[BLOCK] = {0};
        for (size_t j = 0; j < m; ++j) {
            const double *col = a + i*m + j*BLOCK;
            for (size_t k = 0; k < BLOCK; ++k) sums[k] -= col[k]*w[j];
        }
        memcpy(loss+i, sums, (n-i < BLOCK ? n-i : BLOCK)*sizeof(double));
    }
    int finite = 1;
    for (size_t i = 0; i < n; ++i) finite &= isfinite(loss[i]);
    if (!finite) abort();
    double s[WINDOW];
    double mass = WINDOW * (1-alpha);
    size_t k = (size_t)ceil(mass)-1;
    size_t capacity = 2*(k+1) < WINDOW ? 2*(k+1) : WINDOW;
    size_t known = 0;
    for (size_t i = 0; i <= n-WINDOW; ++i) {
        if (i) {
            double old = loss[i-1], next = loss[i+WINDOW-1], floor = s[known-1];
            if (old < floor && next <= floor) {
                out[2*i] = out[2*i-2];
                out[2*i+1] = out[2*i-1];
                continue;
            }
            size_t from = old <= floor ? known-1 : position(s, known, old);
            if (next < floor && known < WINDOW) {
                memmove(s+from, s+from+1, (known-from-1)*sizeof(double));
                --known;
            } else {
                size_t to = position(s, known, next);
                if (old < floor && known < capacity) {
                    memmove(s+to+1, s+to, (known-to)*sizeof(double));
                    s[to] = next;
                    ++known;
                } else if (from < to) {
                    memmove(s+from, s+from+1, (to-from-1)*sizeof(double));
                    s[to-1] = next;
                } else {
                    memmove(s+to+1, s+to, (from-to)*sizeof(double));
                    s[to] = next;
                }
            }
        }
        if (known <= k) {
            refill(s, loss+i, (int)capacity);
            known = capacity;
        }
        double q = s[k], excess = 0;
        for (size_t j = 0; j < k; ++j) excess += s[j]-q;
        out[2*i] = q;
        out[2*i+1] = q + excess/mass;
        if (!isfinite(out[2*i+1])) abort();
    }
}

int main(int argc, char **argv) {
    if (argc != 4) return 1;
    size_t n = strtoul(argv[1], NULL, 10), m = strtoul(argv[2], NULL, 10);
    size_t batch = strtoul(argv[3], NULL, 10);
    if (!batch || n < WINDOW || !m || n > 1000000 || m > 10000) return 1;
    double *a = calloc(((n+BLOCK-1)/BLOCK)*BLOCK*m, sizeof(double));
    double *w = malloc(m*sizeof(double)), *loss = malloc(n*sizeof(double));
    size_t count = 2*(n-WINDOW+1);
    double *out = malloc(count*sizeof(double));
    if (!a || !w || !loss || !out) return 1;
    for (size_t j = 0; j < m; ++j) w[j] = 1.0/m;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < m; ++j)
            if (fread(a + (i/BLOCK*m+j)*BLOCK+i%BLOCK, sizeof(double), 1, stdin) != 1) return 1;
    long long elapsed[9];
    double *results = malloc(9*count*sizeof(double));
    if (!results) return 1;
    for (int i = 0; i < 11; ++i) {
        struct timespec b, e;
        clock_gettime(CLOCK_MONOTONIC, &b);
        for (size_t rep = 0; rep < batch; ++rep) {
            rolling(n, m, a, w, loss, out, 0.95);
            __asm__ volatile("" : : "r"(out) : "memory");
        }
        clock_gettime(CLOCK_MONOTONIC, &e);
        if (i >= 2) {
            elapsed[i-2] = (long long)(e.tv_sec-b.tv_sec)*1000000000+e.tv_nsec-b.tv_nsec;
            memcpy(results+(i-2)*count, out, count*sizeof(double));
        }
    }
    for (int i = 0; i < 9; ++i) {
        const double *row = results + i*count;
        printf("%lld [", elapsed[i]);
        for (size_t j = 0; j < count; j+=2)
            printf("%s[%.17g,%.17g]", j ? "," : "", row[j], row[j+1]);
        puts("]");
    }
    free(results);
    free(out);
    free(loss);
    free(w);
    free(a);
    return 0;
}
