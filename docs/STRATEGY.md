# Strategy on how to make gpux stable even if wgpu isn't

# Part 1: Opaque Air

Wgpu has a lot of structs with public fields which must be constructed using
struct-literal syntax. Its awkward coz a wole set of reasons:

1. ugly `..Default::default` at the end of 80% of literals;
2. API churn on each quite-frequent breaking update;

At the moment before writing this document I had much more reasons in my head
but now can remember only these two; nevermind.

Just make struct either opaque (with no `pub` fields) or non-exhaustive; It will
solve up to 40% of the pain.

All of these also applicable to enums: prefer writing `#[non_exhaustive]` if you
are not sure that enum will never grow. If you are not sure that enum will never
be reduced, hide it behind the newtype with `is_` methods and/or inner data
getters.

# Part 2: Bob the Builder

Don't provide `FooBar::new` with googol of parameters. It's as painful as
literal structs. Learn the lesson wgpu API gives you: Rust is not JS.

Use builder pattern instead:

```rust

pub struct FooBar {
    foo: Bar,
    baz: Qux,
    ..
}

#[derive(Default)]
pub struct NewFooBar {
    foo: Option<Bar>,
    baz: Option<Qux>,
}

impl NewFooBar {
    pub fn foo(mut self, foo: Bar) -> Self {
        self.foo = Some(foo);
        self
    }

    pub fn baz(mut self, baz: Qux) -> Self {
        self.baz = Some(baz);
        self
    }

    pub fn finish(self) -> FooBar {
        let (foo, baz) = (self.foo.or_default(), self.baz.or_default());
        FooBar { foo, baz }
    }
}

impl Build for FooBar {
    type Builder = NewFooBar;

    fn build() -> Self::Builder {
        Default::default()
    }
}
```

There is also some workaround planned for builder pattern, so there is a chance
for this work to be simplified with our procedure macros.

## Part 2b: When `new` is allowed

A positional constructor (`Foo::new(a, b)`, `gpu.create_foo(a, b)`) is a promise
that these exact arguments are enough, forever. Make that promise only when the
contract cannot grow:

* the type is a plain value wrapper whose meaning is fixed (`DisplaySource::new`
  wraps a display, `WindowRef::new` wraps a window);
* the function does one fixed thing with one obvious input
  (`create_buffer(len)` makes a zeroed buffer, `create_buffer_from(&[T])` copies
  data).

Everything else takes a spec made with a builder: `gpu.create_pipeline(&spec)`
where `PipelineSpec::build()...finish()`. A spec can gain options, defaults and
even ignored options without breaking anyone. When in doubt, use a spec.

Resources are created by methods of the object that owns them (`Gpu::create_*`),
not by `Type::new(&owner, ..)`, so the creation API has one shape everywhere.

# Part 3: Hermetic as the ISS

In gpux' user's POV, **gpux** is the vocabulary. don't push wgpu's types to our
public API, even if it looks like convenient and harmless shortcut. wgpu API
must be completely gone in our API. If wgpu's type completely matches what you
want to provide (which must be quite a rare condition), use newtype pattern:

```rust
use wgpu::FooBar as WFooBar;

pub struct FooBar(WFooBar);

impl FooBar {
    fn baz(&self, qux: Quux) -> Corge {
        self.0.baz(qux)
    }

    ..
}

/* replicate all needed WFooBar's traits too. */
```

# Part 4: Old Father's Barrel

Let's resolve one problem. In old wgpu API things worked like that:

```rust
FooBar::run_loop(|ctx, whatever| /* your per-frame code */ ..)
```

But in next update it was remade like that:

```rust
let foobar = FooBar::new();

foobar.run_with(|ctx, whatever| /* your per-frame code */ ..)
```

How to update gpux to use newest wgpu without API break?

There are two ways how to solve this problems.

## Option A: Provide both ways, schedule old way to deprecate

Acceptable only for wgpu's security-related API breaks or if breakage has
dramatical influence on performance. In this case, recreate our stable API
**and** provide new way. Old, stable way must be marked as deprecated with
**associated deletion version** to make users always know, when deprecated API
will churn.

## Option B: If it looks as lemon and tastes as lemon, it is a lemon

Just recreate (IOW, simulate) old, well-known API on the new wgpu version. Even
if it would be a bit dirty solution, if it works good enough and doesn't break
user's codebases, it's OK. But if simulation's effect on performance creates a
drama, or if wgpu had changed API because of security / soundness hole, you must
select Option A.

# More Parts: Coming Soon
