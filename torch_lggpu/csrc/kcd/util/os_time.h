/* Copyright (c) 2026 Ilikara <3435193369@qq.com>
 * SPDX-License-Identifier: MIT
 *
 * Mesa compatibility shims for the standalone KCD client.
 *
 * lggpu_kcd.c and lggpu_kcd_launch.c were written inside the gallium driver and
 * use exactly four things from mesa: os_time_get_nano(), os_time_sleep(),
 * simple_mtx_lock() and simple_mtx_unlock().  Reimplementing them here keeps the
 * copies of those two files byte-identical to the driver's, which matters
 * because they are the code path that already works on hardware -- the less
 * they change, the less there is to re-verify.
 */
#pragma once

#include <pthread.h>
#include <stdint.h>
#include <time.h>

static inline int64_t
os_time_get_nano(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (int64_t)ts.tv_sec * INT64_C(1000000000) + ts.tv_nsec;
}

static inline void
os_time_sleep(int64_t usecs)
{
   struct timespec ts;
   ts.tv_sec = usecs / 1000000;
   ts.tv_nsec = (usecs % 1000000) * 1000;
   nanosleep(&ts, NULL);
}

typedef pthread_mutex_t simple_mtx_t;

#define SIMPLE_MTX_INITIALIZER PTHREAD_MUTEX_INITIALIZER

static inline void
simple_mtx_init(simple_mtx_t *mtx, int type)
{
   (void)type;
   pthread_mutex_init(mtx, NULL);
}

static inline void
simple_mtx_destroy(simple_mtx_t *mtx)
{
   pthread_mutex_destroy(mtx);
}

static inline void
simple_mtx_lock(simple_mtx_t *mtx)
{
   pthread_mutex_lock(mtx);
}

static inline void
simple_mtx_unlock(simple_mtx_t *mtx)
{
   pthread_mutex_unlock(mtx);
}
