#pragma once
// Narrow, exception-safe C interface for GPU array libraries. All pointers
// except configuration, the optional surface path and the report are device
// addresses. The caller retains ownership of its stream and all tensors.
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    int roots, level, layers, adapt_every, directional;
    double dt, nu, wale, radius, speed, heave, spin, stretch;
    double pivot[3];
    const char* surface;
} DiffibmConfig;

typedef struct {
    int step, leaves, changes, failures;
    double energy, energy_tangent, flux_divergence, finite;
} DiffibmHealth;

void* diffibm_create(const DiffibmConfig* config);
void diffibm_destroy(void* handle);
const char* diffibm_error(void);
// xyz: [count,3]. omega: [1] or [2] (value, tangent). obs: [count,5]
// or [count,5,2]. Five channels are u, v, w, modified pressure and validity.
// With reset=1 reset before applying the action. steps=0 only samples.
int diffibm_step(void* handle,int reset,int steps,const double* omega,
                 const double* xyz,int count,double* obs,void* stream);
// output: [5] or [5,2]. Fx, Fy, Fz, interval, valid. First call after
// construction/reset establishes the reference momentum (valid=0).
int diffibm_load(void* handle,double* output,void* stream);
int diffibm_health(void* handle,DiffibmHealth* report);
#ifdef __cplusplus
}
#endif
