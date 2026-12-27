"""Independent exterior Neumann reference for the impulsive foil test.

Offline verification only. The CUDA pressure projection never calls this
script or uses a panel solution as an input. Requires NumPy.
"""
import numpy as np


def contour(points, shape, power):
    theta = np.linspace(0., np.pi, points+1)
    z = (1.+shape)*np.exp(1j*theta)-shape
    z[0], z[-1] = 1., -1.-2.*shape
    # Write the inverse map in the dissertation's convention. The
    # preimage circle is scaled by power/2 for unit far-field speed.
    q = ((z-1)/(z+1))**power
    width = (1.-(shape/(1.+shape))**power)/4
    upper = 1.+4*width*q/(1-q)
    upper[-1] = 0.
    curve = np.r_[upper, upper[-2:0:-1].conj()]
    return curve, width, (theta[1:]+theta[:-1])/2


def solve(curve):
    # Constant source and double layer panels, midpoint collocation.
    # The prescribed normal impulse gradient in the exterior domain
    # equals n_y with n directed OUT of the body. No circulation.
    delta = np.roll(curve, -1)-curve
    length = abs(delta)
    tangent = delta/length
    normal = -1j*tangent
    centre = curve+.5*delta
    rel = (curve[None, :]-centre[:, None])*np.conj(tangent)
    start, depth = rel.real, -rel.imag
    end = start+length
    turn = np.arctan2(length*depth, depth*depth+start*end)
    np.fill_diagonal(turn, 0.)
    # Integrate -log(r) along each straight segment, including self.
    single = start*np.log(np.hypot(start, depth))-end*np.log(np.hypot(end, depth))+length-depth*turn
    np.fill_diagonal(turn, np.pi)
    pressure = np.linalg.solve(turn, single@normal.imag)
    return centre, pressure, delta


def verify(count, shape, power):
    z, width, theta = contour(count, shape, power)
    centre, p, dz = solve(z)
    jump = p[:count]-p[:count-1:-1]
    x = centre[:count].real
    y = centre[:count].imag
    dx = -dz[:count].real
    assert np.all(dx > 0)
    theory = 8*width*(1+shape)/power*np.sin(theta)-2*y
    error = np.sqrt((dx@(jump-theory)**2)/(dx@theory**2))
    at_probe = np.interp(.133, x[::-1], jump[::-1])
    print(f"panels/side={count} shape={shape} power={power} weighted_L2={error:.7g} "
          f"mass={dx@jump:.9f} jump_0133={at_probe:.9f}")
    return error, at_probe


if __name__ == "__main__":
    for shape, power in ((.09, 2.), (.12, 1.93), (.06, 1.90)):
        coarse, _ = verify(64, shape, power)
        medium, _ = verify(256, shape, power)
        fine, q = verify(512, shape, power)
        assert fine < medium < coarse and fine < .001
        if power == 1.93:
            assert abs(q-.667) < .0001
