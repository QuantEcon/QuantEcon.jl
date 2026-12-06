abstract type AbstractUtility end

"""
    derivative(u, c)

Evaluate the derivative of the utility function `u` at `c`.

Methods are defined for `LogUtility`, `CRRAUtility`, `CFEUtility`, and
`EllipticalUtility`. For the first three types, `u` is extrapolated linearly
below `1e-10`, so that the derivative is constant there.

# Arguments

- `u::AbstractUtility`: Utility function.
- `c::Real`: Point at which the derivative is evaluated.

# Returns

- `du::Real`: Derivative of `u` at `c`.
"""
derivative

"""
    inv(u, x)

Evaluate the inverse of the utility function `u` at `x`, that is, return `c`
such that `u(c)` is equal to `x`.

Methods are defined for `LogUtility`, `CRRAUtility`, and `CFEUtility`. For
these types, the function inverted is the functional form given in the
docstring of the type, without the linear extrapolation that `u` applies below
`1e-10`. Accordingly, `u(inv(u, x))` is equal to `x` (up to rounding errors)
only if `x` is in the range of that functional form and the value returned is
not smaller than `1e-10`. Whether `x` is in the range is not checked: if it is
not, a meaningless value is returned or a `DomainError` is thrown.

# Arguments

- `u::AbstractUtility`: Utility function.
- `x::Real`: Utility level at which the inverse is evaluated.

# Returns

- `c::Real`: Value at which `u` attains `x`.
"""
inv(u::AbstractUtility, x::Real)

"""
    derivativeinv(u, x)

Evaluate the inverse of the derivative of the utility function `u` at `x`, that
is, return `c` such that `derivative(u, c)` is equal to `x`.

Methods are defined for `LogUtility`, `CRRAUtility`, and `CFEUtility`. For
these types, the function inverted is the derivative of the functional form
given in the docstring of the type, without the linear extrapolation that `u`
applies below `1e-10`, where `derivative(u, c)` is constant. Accordingly, for
positive values of the parameters of `u`, `derivative(u, derivativeinv(u, x))`
is equal to `x` (up to rounding errors) only if `x` is in the range of that
derivative (`x > 0` for `LogUtility` and `CRRAUtility`, `x < 0` for
`CFEUtility`) and the value returned is not smaller than `1e-10`, that is,
`x <= derivative(u, 1e-10)`. Whether `x` is in the range is not checked: if it
is not, a meaningless value is returned or a `DomainError` is thrown.

# Arguments

- `u::AbstractUtility`: Utility function.
- `x::Real`: Value of the derivative at which the inverse is evaluated.

# Returns

- `c::Real`: Value at which the derivative of `u` attains `x`.
"""
derivativeinv

#
# Separable utility
#

# Consumption utility

@doc doc"""
    LogUtility

Type used to evaluate log utility. Log utility takes the form

```math
u(c) = \xi \log(c)
```

Additionally, this code assumes that if c < 1e-10 then

```math
u(c) = \xi (\log(10^{-10}) + 10^{10} * (c - 10^{-10}))
```

# Fields

- `ξ::Float64`: Scaling parameter for the utility function.

"""
struct LogUtility <: AbstractUtility
    ξ::Float64
end

LogUtility() = LogUtility(1.0)

(u::LogUtility)(c::Real) =
    c > 1e-10 ? u.ξ*log(c) : u.ξ*(log(1e-10) + 1e10*(c - 1e-10))
derivative(u::LogUtility, c::Real) =
    c > 1e-10 ? u.ξ / c : u.ξ*1e10*one(c)
inv(u::LogUtility, x::Real) = exp(x / u.ξ)
derivativeinv(u::LogUtility, x::Real) = u.ξ / x

@doc doc"""
    CRRAUtility

Type used to evaluate CRRA utility. CRRA utility takes the form

```math
u(c) = \xi (c^{1 - \gamma} - 1) / (1 - \gamma)
```

Additionally, this code assumes that if c < 1e-10 then

```math
u(c) = \xi (((10^{-10})^{1 - \gamma} - 1) / (1 - \gamma) + (10^{-10})^{-\gamma} * (c - 10^{-10}))
```

# Fields

- `γ::Float64`: Coefficient of relative risk aversion.
- `ξ::Float64`: Scaling parameter for the utility function.

"""
struct CRRAUtility <: AbstractUtility
    γ::Float64
    ξ::Float64

    function CRRAUtility(γ, ξ=1.0)
        if abs(γ - 1.0) < 1e-8
            error("Your value for γ is very close to 1... Consider using LogUtility")
        end

        return new(γ, ξ)
    end
end

(u::CRRAUtility)(c::Real) =
    c > 1e-10 ?
           u.ξ * (c^(1.0 - u.γ) - 1.0) / (1.0 - u.γ) :
           u.ξ * ((1e-10^(1.0 - u.γ) - 1.0) / (1.0 - u.γ) + 1e-10^(-u.γ)*(c - 1e-10))
derivative(u::CRRAUtility, c::Real) =
    c > 1e-10 ? u.ξ * c^(-u.γ) : u.ξ*1e-10^(-u.γ)*one(c)
inv(u::CRRAUtility, x::Real) =
    ((1.0 - u.γ) * x / u.ξ + 1.0)^(1.0 / (1.0 - u.γ))
derivativeinv(u::CRRAUtility, x::Real) = (u.ξ / x)^(1.0 / u.γ)


# Labor Utility

@doc doc"""
    CFEUtility

Type used to evaluate constant Frisch elasticity (CFE) utility. CFE
utility takes the form

```math
v(l) = -\xi l^{1 + 1/\phi} / (1 + 1/\phi)
```

where l is hours worked.

Additionally, this code assumes that if l < 1e-10 then

```math
v(l) = -\xi ((10^{-10})^{1 + 1/\phi} / (1 + 1/\phi) + (10^{-10})^{1/\phi} * (l - 10^{-10}))
```

# Fields

- `ϕ::Float64`: Frisch elasticity of labor supply.
- `ξ::Float64`: Scaling parameter for the utility function.

"""
struct CFEUtility <: AbstractUtility
    ϕ::Float64
    ξ::Float64

    function CFEUtility(ϕ, ξ=1.0)
        if abs(ϕ - 1.0) < 1e-8
            error("Your value for ϕ is very close to 1... Consider using LogUtility")
        end

        return new(ϕ, ξ)
    end
end

(u::CFEUtility)(l::Real) =
    l > 1e-10 ?
           -u.ξ * l^(1.0 + 1.0/u.ϕ)/(1.0 + 1.0/u.ϕ) :
           -u.ξ * (1e-10^(1.0 + 1.0/u.ϕ)/(1.0 + 1.0/u.ϕ) + 1e-10^(1.0/u.ϕ) * (l - 1e-10))
derivative(u::CFEUtility, l::Real) =
    l > 1e-10 ? -u.ξ * l^(1.0/u.ϕ) : -u.ξ * 1e-10^(1.0/u.ϕ) * one(l)
inv(u::CFEUtility, x::Real) =
    (-(1.0 + 1.0/u.ϕ) * x / u.ξ)^(1.0 / (1.0 + 1.0/u.ϕ))
derivativeinv(u::CFEUtility, x::Real) = (-(x / u.ξ))^u.ϕ


@doc doc"""
    EllipticalUtility

Type used to evaluate elliptical utility function. Elliptical utility takes the form

```math
v(l) = b (1 - l^\mu)^{1 / \mu}
```

where l is hours worked.

# Fields

- `b::Float64`: Scaling parameter for the utility function.
- `μ::Float64`: Curvature parameter for the utility function.

"""
struct EllipticalUtility <: AbstractUtility
    b::Float64
    μ::Float64
end

# These defaults are pulled straight from Evans Phillips 2017
EllipticalUtility(;b=0.5223, μ=2.2926) = EllipticalUtility(b, μ)

(u::EllipticalUtility)(l::Real) =
    u.b * (1.0 - l^u.μ)^(1.0 / u.μ)
derivative(u::EllipticalUtility, l::Real) =
    -u.b * (1.0 - l^u.μ)^(1.0/u.μ - 1.0) * l^(u.μ - 1.0)
