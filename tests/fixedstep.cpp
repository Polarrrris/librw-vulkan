// Standalone CPU test: no game assets, renderer or window required.
#include <stdio.h>
#include <stdlib.h>
#include "../src/rwbase.h"
#include "../src/rwfixedstep.h"

#define CHECK(expr) do { if(!(expr)){ fprintf(stderr, "Failed line %d: %s\n", __LINE__, #expr); return 1; } } while(0)

int main(void)
{
	rw::FixedStepClock<60, 4> clock;
	rw::int64 last = 0;
	unsigned ticks = 0;
	for(int i = 1; i <= 144 * 60; i++){
		rw::int64 now = 1000000000LL * i / 144;
		auto frame = clock.advance(now - last);
		last = now;
		CHECK(!frame.discontinuity && frame.alpha >= 0 && frame.alpha < 1);
		ticks += frame.ticks;
	}
	CHECK(ticks == 3600 && clock.advance(0).alpha == 0);
	CHECK(clock.advance(25000000).alpha == 0.5);
	clock.reset();
	CHECK(clock.advance(10000000).ticks == 0);
	auto stalled = clock.advance(250000000);
	CHECK(stalled.ticks == 4 && stalled.discontinuity && stalled.alpha == 0);
	CHECK(clock.advance(0).ticks == 0);
	CHECK(clock.advance(-1).discontinuity);
	CHECK(clock.advance(2000000000LL).ticks == 0);

	CHECK(rw::interpolateScalar(4, -8, 0.5f) == -2);
	CHECK(rw::interpolateWrapped(350, 10, 360, 0.5f) == 360);
	CHECK(rw::interpolateWrapped(10, 350, 360, 0.5f) == 0);
	rw::Matrix a, b;
	a.setIdentity();
	rw::Matrix::makeRotation(&b, rw::Quat::rotation(float(M_PI / 2), rw::makeV3d(0, 0, 1)));
	b.pos = rw::makeV3d(8, 4, -2);
	rw::Matrix mid = rw::interpolateRigid(a, b, 0.5f);
	CHECK(fabsf(mid.right.x - sqrtf(0.5f)) < 1e-5f);
	CHECK(fabsf(mid.right.y - sqrtf(0.5f)) < 1e-5f);
	CHECK(fabsf(rw::dot(mid.up, mid.right)) < 1e-5f);
	CHECK(mid.pos.x == 4 && mid.pos.y == 2 && mid.pos.z == -1);
	CHECK(rw::interpolateRigid(a, b, 0).pos.x == 0);
	CHECK(rw::interpolateRigid(a, b, 1).pos.x == 8);
	CHECK(a.pos.x == 0 && b.pos.x == 8);
	CHECK(rw::isRigidTransform(mid));
	rw::Matrix scaled = a;
	scaled.right.x = 2;
	CHECK(!rw::isRigidTransform(scaled));
	scaled.right.x = -1;
	CHECK(!rw::isRigidTransform(scaled));
	scaled.right.x = 1;
	scaled.up.x = 0.05f;
	CHECK(!rw::isRigidTransform(scaled));
	rw::LocalPose start = {rw::makeQuat(1, 0, 0, 0), a.pos};
	rw::LocalPose end = {rw::negate(start.rotation), b.pos};
	auto sample = rw::interpolatePose(start, end, 0.5f);
	CHECK(fabsf(sample.rotation.w) == 1 && sample.translation.x == 4);
	start.rotation = rw::makeQuat(0, 0, 0, 0);
	CHECK(rw::interpolatePose(start, end, 0.5f).rotation.w == -1);
	puts("Fixed-step clock, rigid transform and local pose interpolation passed");
	return 0;
}
