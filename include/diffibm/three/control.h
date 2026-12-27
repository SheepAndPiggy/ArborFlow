#pragma once
#include <stdint.h>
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

// Additional initial and forcing conditions for the flexible-wing case.
// The original config and creation function keep their binary layout.
typedef struct {
    double background, drive, bend;
    const char* mode;
} DiffibmCase;

typedef struct {
    int step, leaves, changes, failures;
    double energy, energy_tangent, flux_divergence, finite;
} DiffibmHealth;

void* diffibm_create(const DiffibmConfig* config);
void* diffibm_create_case(const DiffibmConfig* config,const DiffibmCase* scenario);
void* diffibm_create_adaptive(const DiffibmConfig* config,const DiffibmCase* scenario,
                             double wake_tolerance);
// Explicit wall treatment. A nonzero membrane flag requires a rigid
// mid-surface and zero stretch. The earlier entry points use gap 1.
void* diffibm_create_wall(const DiffibmConfig* config,const DiffibmCase* scenario,
                         double wake_tolerance,double probe_gap,int membrane);
// Optional periodic wrapping of a compact imported surface. Existing
// entry points retain their original motion envelope.
void* diffibm_create_periodic(const DiffibmConfig* config,const DiffibmCase* scenario,
                             double wake_tolerance,double probe_gap,int membrane,int periodic_surface);
// Select a resolved solid, effective numerical sheet or physical mid-surface.
// A sheet with a spanwise mode requires MID_SURFACE or MOMENT_SHEET.
// Legacy entry points keep treating every nonzero membrane flag identically.
enum DiffibmInterface { DIFFIBM_SOLID, DIFFIBM_SHEET, DIFFIBM_MID_SURFACE, DIFFIBM_MOMENT_SHEET };
// Optional flags ORed into wall_type for the interface and design constructors.
enum DiffibmWallFlag { DIFFIBM_WALL_BAND = 256, DIFFIBM_COMMUTING_TRANSFER = 512,
                       DIFFIBM_SMOOTH_UPWIND = 1024, DIFFIBM_SMOOTH_SOLID = 2048 };
void* diffibm_create_interface(const DiffibmConfig* config,const DiffibmCase* scenario,
                              double wake_tolerance,double probe_gap,int wall_type,int periodic_surface);
// Static shape in the original material frame. Optional [vertices,3]
// displacement and directional derivative on this GPU, at least one
// required. Consume the inputs on the caller stream at construction.
// A direction requires config->directional. Keep z fixed with a bend mode.
void* diffibm_create_design(const DiffibmConfig* config,const DiffibmCase* scenario,
                           double wake_tolerance,double probe_gap,int wall_type,int periodic_surface,
                           const double* displacement,const double* direction,int vertices,void* stream);
void diffibm_destroy(void* handle);
const char* diffibm_error(void);
// xyz: [count,3]. omega: [1] or [2] (value, tangent). With a supplied
// span mode, append one matching scalar for the extra bend rate, giving
// [2] or [2,2] in directional mode. obs: [count,5]
// or [count,5,2]. Five channels are u, v, w, modified pressure and validity.
// With reset=1 reset before applying the action. steps=0 only samples.
int diffibm_step(void* handle,int reset,int steps,const double* omega,
                 const double* xyz,int count,double* obs,void* stream);
// output: [5] or [5,2]. Fx, Fy, Fz, interval, valid. First call after
// construction/reset establishes the reference momentum (valid=0).
int diffibm_load(void* handle,double* output,void* stream);
// Returns the current leaf count, or -1 on error. Call with a null
// output and count=0 to query the required size. Otherwise copy
// [count,2] (Morton code, octree level) to a device int64 array.
int diffibm_leaf_layout(void* handle,int64_t* output,int count,void* stream);
// Number of original triangles, or zero for an analytic body.
int diffibm_facet_count(void* handle);
// Instantaneous observations. total: [12] contains pressure and viscous
// forces, moment, area, coverage and validity. facets: [count,12] contains
// pressure (jump on a sheet), viscous traction, normal, area, moment and
// coverage. Append a dimension of 2 to both in directional mode.
int diffibm_surface_load(void* handle,double* total,double* facets,int count,void* stream);
// sites [N,4] contains input triangle, barycentric weights B and C,
// side (+1 or -1). output [N,13] holds pressure, shear, normal, posed
// position, removed pressure mean, pressure validity and shear validity.
// Directional output has shape [N,13,2]. Site addresses remain fixed.
int diffibm_sample_surface(void* handle,const double* sites,int count,double* output,void* stream);
// One ordered side. stations [N] is always fixed. Add the tangent
// dimension to all other buffers in directional mode. Reference [3]
// holds volume-gauge pressure, dynamic pressure and pressure validity.
// Output [N,4] gives Cp, Cf, pressure validity and shear validity.
int diffibm_section(void* handle,const double* samples,const double* stations,int count,
                    const double* reference,double* output,void* stream);
// Input [N,4] as above. Output [N,4] holds station, slope, kind, regular.
int diffibm_friction_zeros(void* handle,const double* values,const double* stations,int count,
                           double* output,void* stream);
int diffibm_health(void* handle,DiffibmHealth* report);
#ifdef __cplusplus
}
#endif
