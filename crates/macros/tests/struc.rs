//! Integration tests for the `#[struc]` attribute macro.

use gpux_macros::struc;

/// Struct exercising every field attribute.
#[struc(build)]
#[derive(Debug)]
struct Everything {
    #[get]
    id: u32,
    #[set]
    #[default]
    tags: Vec<String>,
    #[default = 5]
    count: u8,
    #[default = String::from("anon")]
    name: String,
    #[get]
    note: Option<String>,
}

/// Struct with no required field: `finish` is infallible.
#[struc(build)]
struct Loose {
    #[default]
    a: u8,
    b: Option<u8>,
}

/// Generic struct with a bound.
#[struc(build)]
struct Wrapper<T: Clone> {
    #[get]
    value: T,
    #[default = 1]
    step: u8,
}

/// Struct without `build`: accessors only.
#[struc]
struct Plain {
    #[get]
    #[set]
    x: i32,
}

/// Defaults are applied and accessors work.
#[test]
fn defaults_and_accessors() {
    let mut e = Everything::build().id(7).finish().unwrap();
    assert_eq!(*e.id(), 7);
    assert_eq!(e.count, 5);
    assert_eq!(e.name, "anon");
    assert!(e.note().is_none());
    e.tags_mut().push("a".to_owned());
    assert_eq!(e.tags, ["a"]);
}

/// Setters override defaults; `Option` setters take the inner type.
#[test]
fn setters_override() {
    let e = Everything::build()
        .id(1)
        .count(9)
        .name("bob".to_owned())
        .note("n".to_owned())
        .finish()
        .unwrap();
    assert_eq!(e.count, 9);
    assert_eq!(e.name, "bob");
    assert_eq!(e.note().map(String::as_str), Some("n"));
}

/// A missing required field is reported by name.
#[test]
fn missing_required_field() {
    let err = Everything::build().finish().unwrap_err();
    assert_eq!(err.field(), "id");
    assert!(err.to_string().contains("required field"));
}

/// Without required fields `finish` returns the struct itself.
#[test]
fn infallible_finish() {
    let l: Loose = Loose::build().b(3).finish();
    assert_eq!(l.a, 0);
    assert_eq!(l.b, Some(3));
}

/// Generics and where-clauses are carried over to the builder.
#[test]
fn generics() {
    let w = Wrapper::<i32>::build().value(9).finish().unwrap();
    assert_eq!(*w.value(), 9);
    assert_eq!(w.step, 1);
}

/// `#[struc]` without `build` only generates accessors.
#[test]
fn accessors_only() {
    let mut p = Plain { x: 1 };
    *p.x_mut() += 1;
    assert_eq!(*p.x(), 2);
}
