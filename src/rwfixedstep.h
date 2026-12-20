#pragma once

namespace rw {

// Supply elapsed monotonic nanoseconds, not a nominal display refresh rate.
// On a discontinuity, collapse pose history after consuming the returned ticks.
template<unsigned Hz, unsigned MaxCatchUp>
class FixedStepClock
{
	static_assert(Hz > 0 && MaxCatchUp > 0, "Invalid fixed step settings");
	int64 phase;
public:
	struct Frame {
		unsigned ticks;
		double alpha;
		bool discontinuity;
	};

	FixedStepClock(void) : phase(0) {}
	void reset(void) { phase = 0; }

	Frame advance(int64 elapsedNs)
	{
		const int64 second = 1000000000;
		if(elapsedNs < 0 || elapsedNs >= second){
			reset();
			return {0, 0.0, true};
		}
		// Multiply before division to avoid drift at rates such as 30 Hz.
		phase += elapsedNs * Hz;
		const unsigned due = unsigned(phase / second);
		if(due > MaxCatchUp){
			reset();
			return {MaxCatchUp, 0.0, true};
		}
		phase %= second;
		return {due, double(phase) / second, false};
	}
};

// For monotonically accumulated angles, use the ordinary scalar interpolation.
inline float32
interpolateScalar(float32 a, float32 b, float32 alpha)
{
	return a + (b - a) * alpha;
}

// Only for values wrapped into a single turn (e.g. a rotor crossing zero).
inline float32
interpolateWrapped(float32 a, float32 b, float32 period, float32 alpha)
{
	float32 delta = b - a;
	if(delta > period * 0.5f) delta -= period;
	if(delta < -period * 0.5f) delta += period;
	return a + delta * alpha;
}

// Local rotation and translation only. Animation cursors stay with the caller.
struct LocalPose
{
	Quat rotation;
	V3d translation;
};

inline LocalPose
interpolatePose(const LocalPose &a, const LocalPose &b, float32 alpha)
{
	if(alpha <= 0.0f) return a;
	if(alpha >= 1.0f) return b;
	// Uninitialised animation channels can contain a zero quaternion.
	if(!(normsq(a.rotation) > 1.0e-12f && normsq(b.rotation) > 1.0e-12f))
		return b;
	return {normalize(slerp(normalize(a.rotation), normalize(b.rotation), alpha)),
	        lerp(a.translation, b.translation, alpha)};
}

// Scale, shear and reflections cannot be represented by a unit quaternion.
inline bool
isRigidTransform(const Matrix &m)
{
	const float32 tolerance = 0.01f;
	return fabsf(dot(m.right, m.right) - 1.0f) < tolerance &&
	       fabsf(dot(m.up, m.up) - 1.0f) < tolerance &&
	       fabsf(dot(m.at, m.at) - 1.0f) < tolerance &&
	       fabsf(dot(m.right, m.up)) < tolerance &&
	       fabsf(dot(m.up, m.at)) < tolerance &&
	       fabsf(dot(m.at, m.right)) < tolerance &&
	       dot(cross(m.right, m.up), m.at) > 0.0f;
}

// Render-only interpolation of rigid transforms. No scale, shear or reflection.
inline Matrix
interpolateRigid(Matrix previous, Matrix current, float32 alpha)
{
	if(alpha <= 0.0f) return previous;
	if(alpha >= 1.0f) return current;
	LocalPose pose = interpolatePose({previous.getRotation(), previous.pos},
	                                 {current.getRotation(), current.pos}, alpha);
	Matrix result;
	Matrix::makeRotation(&result, pose.rotation);
	result.pos = pose.translation;
	return result;
}

}
