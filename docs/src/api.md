# Library

---

```@meta
CurrentModule = TaylorIntegration
```

## Exported functions

```@docs
taylorinteg
taylorinteg!
lyap_taylorinteg
@taylorize
firsttime
lasttime
```

## Exported types

```@docs
TaylorSolution
```

## Internal

```@autodocs
Modules = [TaylorIntegration]
Public = false
```

### Taylor coefficients from Julia's intermediate representation

```@docs
TaylorIntegration.TaylorizeIR
```

```@autodocs
Modules = [TaylorIntegration.TaylorizeIR]
Public = false
```

## Index

```@index
Pages = ["api.md"]
Order = [:function]
```
