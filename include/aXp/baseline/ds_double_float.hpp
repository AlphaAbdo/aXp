#pragma once

#ifdef __CUDACC__
    #define ADDFLAG __host__ __device__
#else
    #define ADDFLAG
#endif

#include <cmath>

#ifndef __CUDA_ARCH__
#include <ostream>
#endif

namespace ds2 {

template <typename R>
ADDFLAG inline R ds_fma(R a, R b, R c) {
    return fma(a, b, c);
}

template <typename R>
ADDFLAG inline void quick_two_sum(R a, R b, R& s, R& e) {
    s = a + b;
    e = b - (s - a);
}

template <typename R>
ADDFLAG inline void two_sum(R a, R b, R& s, R& e) {
    s = a + b;
    R bb = s - a;
    e = (a - (s - bb)) + (b - bb);
}

template <typename R>
ADDFLAG inline void two_prod(R a, R b, R& p, R& e) {
    p = a * b;
    e = ds_fma(a, b, -p);
}

template <typename R>
struct triple_float_r {
    R hi;
    R mid;
    R lo;

    ADDFLAG triple_float_r() : hi(0), mid(0), lo(0) {}

    template <typename T>
    ADDFLAG triple_float_r(T v) : hi((R)v), mid(0), lo((R)((double)v - (double)hi)) {}

    ADDFLAG triple_float_r(R h, R m, R l) : hi(h), mid(m), lo(l) {}

    template <typename T>
    ADDFLAG triple_float_r(const triple_float_r<T>& o)
        : hi((R)o.hi), mid((R)o.mid), lo((R)o.lo) {}

    ADDFLAG operator double() const { return (double)hi + (double)mid + (double)lo; }
    ADDFLAG operator float() const { return (float)((double)hi + (double)mid + (double)lo); }

    ADDFLAG static triple_float_r renorm(R a0, R a1, R a2) {
        R s0, e0, s1, e1;
        quick_two_sum(a1, a2, s1, e1);
        quick_two_sum(a0, s1, s0, e0);
        return triple_float_r(s0, e0, e1);
    }

    template <typename T>
    ADDFLAG triple_float_r operator+(const T& rhsv) const {
        triple_float_r rhs(rhsv);
        R s0, e0, s1, e1;
        two_sum(hi, rhs.hi, s0, e0);
        two_sum(mid, rhs.mid, s1, e1);
        R t1, t1e;
        two_sum(e0, s1, t1, t1e);
        R t2 = lo + rhs.lo + e1 + t1e;
        return renorm(s0, t1, t2);
    }

    template <typename T>
    ADDFLAG triple_float_r operator-(const T& rhsv) const {
        triple_float_r rhs(rhsv);
        return (*this) + triple_float_r(-rhs.hi, -rhs.mid, -rhs.lo);
    }

    template <typename T>
    ADDFLAG triple_float_r operator*(const T& rhsv) const {
        triple_float_r rhs(rhsv);
        R p0, e0;
        two_prod(hi, rhs.hi, p0, e0);
        R p1 = hi * rhs.mid + mid * rhs.hi;
        R p2 = hi * rhs.lo + mid * rhs.mid + lo * rhs.hi;

        R t1, t1e;
        two_sum(e0, p1, t1, t1e);
        R t2 = p2 + t1e;
        return renorm(p0, t1, t2);
    }

    template <typename T>
    ADDFLAG triple_float_r operator/(const T& rhsv) const {
        triple_float_r rhs(rhsv);
        R q0 = hi / rhs.hi;
        triple_float_r r = (*this) - rhs * q0;
        R q1 = r.hi / rhs.hi;
        r = r - rhs * q1;
        R q2 = r.hi / rhs.hi;
        return renorm(q0, q1, q2);
    }

    ADDFLAG bool operator==(const triple_float_r& other) const {
        return hi == other.hi && mid == other.mid && lo == other.lo;
    }
    ADDFLAG bool operator!=(const triple_float_r& other) const { return !(*this == other); }

    ADDFLAG bool operator<(const triple_float_r& other) const {
        if (hi != other.hi) return hi < other.hi;
        if (mid != other.mid) return mid < other.mid;
        return lo < other.lo;
    }
    ADDFLAG bool operator>(const triple_float_r& other) const { return other < *this; }
    ADDFLAG bool operator<=(const triple_float_r& other) const { return !(*this > other); }
    ADDFLAG bool operator>=(const triple_float_r& other) const { return !(*this < other); }
};

template <typename R>
ADDFLAG inline triple_float_r<R> fabs_tf(const triple_float_r<R>& x) {
    if (x.hi < (R)0 || (x.hi == (R)0 && x.mid < (R)0) || (x.hi == (R)0 && x.mid == (R)0 && x.lo < (R)0)) {
        return triple_float_r<R>(-x.hi, -x.mid, -x.lo);
    }
    return x;
}

template <typename R>
ADDFLAG inline R tf_to_scalar(const triple_float_r<R>& x) {
    return x.hi + x.mid + x.lo;
}

template <typename R>
ADDFLAG inline void sincos_tf(const triple_float_r<R>& x, triple_float_r<R>& s, triple_float_r<R>& c) {
    const R xv = tf_to_scalar(x);
    s = triple_float_r<R>(::sin(xv));
    c = triple_float_r<R>(::cos(xv));
}

template <typename R>
ADDFLAG inline triple_float_r<R> sin_tf(const triple_float_r<R>& x) {
    return triple_float_r<R>(::sin(tf_to_scalar(x)));
}

template <typename R>
ADDFLAG inline triple_float_r<R> cos_tf(const triple_float_r<R>& x) {
    return triple_float_r<R>(::cos(tf_to_scalar(x)));
}

template <typename R>
ADDFLAG inline triple_float_r<R> exp_tf(const triple_float_r<R>& x) {
    return triple_float_r<R>(::exp(tf_to_scalar(x)));
}

template <typename R>
ADDFLAG inline triple_float_r<R> log_tf(const triple_float_r<R>& x) {
    return triple_float_r<R>(::log(tf_to_scalar(x)));
}

template <typename R>
ADDFLAG inline triple_float_r<R> atan2_tf(const triple_float_r<R>& y, const triple_float_r<R>& x) {
    return triple_float_r<R>(::atan2(tf_to_scalar(y), tf_to_scalar(x)));
}

} // namespace ds2

template <typename R>
class double_float_r {
public:
    R hi;
    R lo;

    ADDFLAG double_float_r() : hi(0), lo(0) {}

    template <typename T>
    ADDFLAG double_float_r(T v) : hi((R)v), lo((R)((double)v - (double)hi)) {}

    ADDFLAG double_float_r(R h, R l) : hi(h), lo(l) {}

    template <typename T>
    ADDFLAG double_float_r(const double_float_r<T>& o)
        : hi((R)o.hi), lo((R)o.lo) {}

    ADDFLAG operator double() const { return (double)hi + (double)lo; }
    ADDFLAG operator float() const { return (float)((double)hi + (double)lo); }

    ADDFLAG static double_float_r renorm(R a, R b) {
        R s, e;
        ds2::quick_two_sum(a, b, s, e);
        return double_float_r(s, e);
    }

    template <typename T>
    ADDFLAG double_float_r operator+(const T& rhsv) const {
        double_float_r rhs(rhsv);
        R s, e1;
        ds2::two_sum(hi, rhs.hi, s, e1);
        R e2 = lo + rhs.lo;
        return renorm(s, e1 + e2);
    }

    template <typename T>
    ADDFLAG double_float_r operator-(const T& rhsv) const {
        double_float_r rhs(rhsv);
        return (*this) + double_float_r(-rhs.hi, -rhs.lo);
    }

    template <typename T>
    ADDFLAG double_float_r operator*(const T& rhsv) const {
        double_float_r rhs(rhsv);
        R p, e;
        ds2::two_prod(hi, rhs.hi, p, e);
        R cross = hi * rhs.lo + lo * rhs.hi;
        return renorm(p, e + cross);
    }

    template <typename T>
    ADDFLAG double_float_r operator/(const T& rhsv) const {
        double_float_r rhs(rhsv);
        R q0 = hi / rhs.hi;
        double_float_r r = (*this) - rhs * q0;
        R q1 = r.hi / rhs.hi;
        return renorm(q0, q1);
    }

    ADDFLAG double_float_r operator-() const {
        return double_float_r(-hi, -lo);
    }

    ADDFLAG bool operator==(const double_float_r& other) const {
        return hi == other.hi && lo == other.lo;
    }
    ADDFLAG bool operator!=(const double_float_r& other) const { return !(*this == other); }

    ADDFLAG bool operator<(const double_float_r& other) const {
        if (hi != other.hi) return hi < other.hi;
        return lo < other.lo;
    }
    ADDFLAG bool operator>(const double_float_r& other) const { return other < *this; }
    ADDFLAG bool operator<=(const double_float_r& other) const { return !(*this > other); }
    ADDFLAG bool operator>=(const double_float_r& other) const { return !(*this < other); }
};

template <typename R>
using triple_float_r = ds2::triple_float_r<R>;

// fma for double_float_r<R>: enables recursive nesting (e.g. double_float_r<double_float_r<double>>).
// Without hardware FMA on R, this is just a*b + c (no extra precision for the product).
// The outer-level TwoProd error will be zero, but cross-terms still capture ~2p bits.
template <typename R>
ADDFLAG inline double_float_r<R> fma(const double_float_r<R>& a, const double_float_r<R>& b, const double_float_r<R>& c) {
    return a * b + c;
}

template <typename R>
ADDFLAG inline double_float_r<R> fabs(const double_float_r<R>& x) {
    return (x.hi < (R)0 || (x.hi == (R)0 && x.lo < (R)0)) ? double_float_r<R>(-x.hi, -x.lo)
                                                           : x;
}

template <typename R>
ADDFLAG inline void sincos(const double_float_r<R>& x, double_float_r<R>* s, double_float_r<R>* c) {
    double xd = (double)x.hi + (double)x.lo;
    double sd = ::sin(xd);
    double cd = ::cos(xd);
    R s_hi = (R)sd;
    R c_hi = (R)cd;
    *s = double_float_r<R>(s_hi, (R)(sd - (double)s_hi));
    *c = double_float_r<R>(c_hi, (R)(cd - (double)c_hi));
}

template <typename R>
ADDFLAG inline double_float_r<R> sin(const double_float_r<R>& x) {
    double_float_r<R> s, c;
    sincos(x, &s, &c);
    return s;
}

template <typename R>
ADDFLAG inline double_float_r<R> cos(const double_float_r<R>& x) {
    double_float_r<R> s, c;
    sincos(x, &s, &c);
    return c;
}

template <typename R>
ADDFLAG inline double_float_r<R> exp(const double_float_r<R>& x) {
    double xd = (double)x.hi + (double)x.lo;
    double ed = ::exp(xd);
    R e_hi = (R)ed;
    return double_float_r<R>(e_hi, (R)(ed - (double)e_hi));
}

template <typename R>
ADDFLAG inline double_float_r<R> log(const double_float_r<R>& x) {
    double xd = (double)x.hi + (double)x.lo;
    double ld = ::log(xd);
    R l_hi = (R)ld;
    return double_float_r<R>(l_hi, (R)(ld - (double)l_hi));
}

template <typename R>
ADDFLAG inline double_float_r<R> atan2(const double_float_r<R>& y, const double_float_r<R>& x) {
    return double_float_r<R>(::atan2(y.hi + y.lo, x.hi + x.lo));
}

template <typename R>
ADDFLAG inline triple_float_r<R> fabs(const triple_float_r<R>& x) {
    return ds2::fabs_tf(x);
}

template <typename R>
ADDFLAG inline triple_float_r<R> sin(const triple_float_r<R>& x) {
    return ds2::sin_tf(x);
}

template <typename R>
ADDFLAG inline triple_float_r<R> cos(const triple_float_r<R>& x) {
    return ds2::cos_tf(x);
}

template <typename R>
ADDFLAG inline triple_float_r<R> exp(const triple_float_r<R>& x) {
    return ds2::exp_tf(x);
}

template <typename R>
ADDFLAG inline triple_float_r<R> log(const triple_float_r<R>& x) {
    return ds2::log_tf(x);
}

template <typename R>
ADDFLAG inline triple_float_r<R> atan2(const triple_float_r<R>& y, const triple_float_r<R>& x) {
    return ds2::atan2_tf(y, x);
}

template <typename R>
ADDFLAG inline void sincos(const triple_float_r<R>& x, triple_float_r<R>* s, triple_float_r<R>* c) {
    ds2::sincos_tf(x, *s, *c);
}

#ifndef __CUDA_ARCH__
template <typename R>
inline std::ostream& operator<<(std::ostream& os, const double_float_r<R>& obj) {
    os << static_cast<double>(obj);
    return os;
}

template <typename R>
inline std::ostream& operator<<(std::ostream& os, const triple_float_r<R>& obj) {
    os << static_cast<double>(obj);
    return os;
}
#endif
