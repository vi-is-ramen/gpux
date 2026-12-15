//! gpux implementation detail: procedural macros used across the workspace.
//!
//! The only public item is the [`struc`] attribute macro. Downstream users
//! should not depend on this crate directly.

use proc_macro::TokenStream;
use proc_macro2::TokenStream as TokenStream2;
use quote::{format_ident, quote};
use syn::{
    Expr, Fields, FieldsNamed, Ident, Item, ItemStruct, Meta, Path, Token, Type,
    parse::{Parse, ParseStream, Parser},
    punctuated::Punctuated,
    spanned::Spanned,
};

/// Enriches a struct with generated accessors and an optional builder.
///
/// Forms: `#[struc]` and `#[struc(build)]`. Only structs with named fields
/// are supported.
///
/// Field attributes (all are consumed by the macro and removed from output):
///
/// * `#[get]` generates `name(&self) -> &T`. For an `Option<T>` field the
///   getter returns `Option<&T>`.
/// * `#[set]` generates `name_mut(&mut self) -> &mut T`.
/// * `#[default]` makes the field optional in the builder, filled with
///   `Default::default()`. Requires `build`.
/// * `#[default = EXPR]` makes the field optional in the builder, filled with
///   `EXPR`. Requires `build`.
/// * A field of type `Option<T>` is always optional (default `None`).
///
/// With `build`, the macro generates a builder `New<StructName>`, an inherent
/// `StructName::build() -> New<StructName>`, and one setter per field named
/// like the field (taking `T`, or the inner `T` of an `Option<T>`).
/// `finish` returns the struct directly when no field is required, and
/// `Result<Struct, New<StructName>Error>` otherwise.
///
/// Generated items use the visibility of the struct and are documented, so
/// `missing_docs` stays quiet in user crates.
///
/// ```ignore
/// #[struc(build)]
/// pub struct Foo {
///     #[get]
///     bar: u32,
///     #[default = 3]
///     baz: u8,
///     qux: Option<String>,
/// }
///
/// let foo = Foo::build().bar(1).finish()?;
/// ```
///
/// # Rejected input
///
/// `#[default]` needs `build`:
///
/// ```compile_fail
/// use gpux_macros::struc;
///
/// #[struc]
/// struct A {
///     #[default]
///     x: u8,
/// }
/// ```
///
/// Only named-field structs are supported:
///
/// ```compile_fail
/// use gpux_macros::struc;
///
/// #[struc]
/// struct B(u8);
/// ```
///
/// A field named `finish` would clash with the builder method:
///
/// ```compile_fail
/// use gpux_macros::struc;
///
/// #[struc(build)]
/// struct C {
///     finish: u8,
/// }
/// ```
///
/// `Option` fields are already optional:
///
/// ```compile_fail
/// use gpux_macros::struc;
///
/// #[struc(build)]
/// struct D {
///     #[default]
///     x: Option<u8>,
/// }
/// ```
///
/// Unknown options are rejected:
///
/// ```compile_fail
/// use gpux_macros::struc;
///
/// #[struc(builder)]
/// struct E {
///     x: u8,
/// }
/// ```
#[proc_macro_attribute]
pub fn struc(args: TokenStream, input: TokenStream) -> TokenStream {
    match expand(args.into(), input.into()) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

/// How the value of a field is obtained when the builder finishes.
enum Fill {
    /// The field must be provided; absence is an error.
    Required,
    /// The field is an `Option<T>`; absence means `None`.
    Optional,
    /// Absence means `Default::default()`.
    Default,
    /// Absence means the given expression.
    Expr(Expr),
}

/// Everything the generator needs to know about one field.
struct Plan {
    /// Field name.
    ident: Ident,
    /// Declared field type.
    ty: Type,
    /// `T` when the declared type is `Option<T>`.
    option_inner: Option<Type>,
    /// Whether `#[get]` was present.
    get: bool,
    /// Whether `#[set]` was present.
    set: bool,
    /// How the builder fills the field.
    fill: Fill,
}

impl Plan {
    /// Type stored (inside an `Option`) by the builder and taken by its setter.
    fn store_ty(&self) -> &Type {
        self.option_inner.as_ref().unwrap_or(&self.ty)
    }
}

/// Returns `T` if `ty` looks like `Option<T>` (any path ending in `Option`).
fn option_inner(ty: &Type) -> Option<&Type> {
    let Type::Path(path) = ty else { return None };
    if path.qself.is_some() {
        return None;
    }
    let segment = path.path.segments.last()?;
    if segment.ident != "Option" {
        return None;
    }
    let syn::PathArguments::AngleBracketed(args) = &segment.arguments else {
        return None;
    };
    if args.args.len() != 1 {
        return None;
    }
    match args.args.first()? {
        syn::GenericArgument::Type(inner) => Some(inner),
        _ => None,
    }
}

/// Parses and strips the `struc` helper attributes of every field.
fn plan_fields(fields: &mut FieldsNamed, build: bool) -> syn::Result<Vec<Plan>> {
    let mut plans = Vec::with_capacity(fields.named.len());
    for field in fields.named.iter_mut() {
        let span = field.span();
        let ident = field
            .ident
            .clone()
            .ok_or_else(|| syn::Error::new(span, "#[struc] needs named fields"))?;
        let (mut get, mut set) = (false, false);
        let mut default: Option<Fill> = None;
        let mut kept = Vec::with_capacity(field.attrs.len());
        for attr in std::mem::take(&mut field.attrs) {
            if attr.path().is_ident("get") {
                attr.meta.require_path_only()?;
                if get {
                    return Err(syn::Error::new_spanned(&attr, "duplicate `#[get]`"));
                }
                get = true;
            } else if attr.path().is_ident("set") {
                attr.meta.require_path_only()?;
                if set {
                    return Err(syn::Error::new_spanned(&attr, "duplicate `#[set]`"));
                }
                set = true;
            } else if attr.path().is_ident("default") {
                if default.is_some() {
                    return Err(syn::Error::new_spanned(&attr, "duplicate `#[default]`"));
                }
                if !build {
                    return Err(syn::Error::new_spanned(
                        &attr,
                        "`#[default]` requires `#[struc(build)]`",
                    ));
                }
                default = Some(match &attr.meta {
                    Meta::Path(_) => Fill::Default,
                    Meta::NameValue(nv) => Fill::Expr(nv.value.clone()),
                    Meta::List(_) => {
                        return Err(syn::Error::new_spanned(
                            &attr,
                            "use `#[default]` or `#[default = EXPR]`",
                        ));
                    }
                });
            } else {
                kept.push(attr);
            }
        }
        field.attrs = kept;
        if build && ident == "finish" {
            return Err(syn::Error::new(
                ident.span(),
                "a field named `finish` clashes with the generated builder method",
            ));
        }
        let inner = option_inner(&field.ty).cloned();
        let fill = match (&inner, default) {
            (Some(_), Some(_)) => {
                return Err(syn::Error::new(
                    span,
                    "`Option` fields are already optional; remove `#[default]`",
                ));
            }
            (Some(_), None) => Fill::Optional,
            (None, Some(fill)) => fill,
            (None, None) => Fill::Required,
        };
        plans.push(Plan {
            ident,
            ty: field.ty.clone(),
            option_inner: inner,
            get,
            set,
            fill,
        });
    }
    Ok(plans)
}

/// Implementation of [`struc`] over `proc_macro2` types.
fn expand(args: TokenStream2, input: TokenStream2) -> syn::Result<TokenStream2> {
    let mut build = false;
    let arg_parser = syn::meta::parser(|meta| {
        if meta.path.is_ident("build") {
            build = true;
            Ok(())
        } else {
            Err(meta.error("unknown `struc` option; the only supported option is `build`"))
        }
    });
    arg_parser.parse2(args)?;

    let mut item: ItemStruct = syn::parse2(input)?;
    let Fields::Named(named) = &mut item.fields else {
        return Err(syn::Error::new_spanned(
            &item.ident,
            "#[struc] supports only structs with named fields",
        ));
    };
    let plans = plan_fields(named, build)?;

    let name = &item.ident;
    let vis = &item.vis;
    let (impl_g, ty_g, where_c) = item.generics.split_for_impl();

    // Accessors.
    let mut accessors = Vec::new();
    for plan in &plans {
        let id = &plan.ident;
        if plan.get {
            let doc = format!("Returns the `{id}` field.");
            accessors.push(match &plan.option_inner {
                Some(inner) => quote! {
                    #[doc = #doc]
                    #[allow(dead_code)]
                    #vis fn #id(&self) -> ::core::option::Option<&#inner> {
                        self.#id.as_ref()
                    }
                },
                None => {
                    let ty = &plan.ty;
                    quote! {
                        #[doc = #doc]
                        #[allow(dead_code)]
                        #vis fn #id(&self) -> &#ty {
                            &self.#id
                        }
                    }
                }
            });
        }
        if plan.set {
            let mid = format_ident!("{}_mut", id);
            let ty = &plan.ty;
            let doc = format!("Returns a mutable reference to the `{id}` field.");
            accessors.push(quote! {
                #[doc = #doc]
                #[allow(dead_code)]
                #vis fn #mid(&mut self) -> &mut #ty {
                    &mut self.#id
                }
            });
        }
    }
    let accessor_impl = if accessors.is_empty() {
        quote!()
    } else {
        quote! {
            impl #impl_g #name #ty_g #where_c {
                #(#accessors)*
            }
        }
    };

    // Builder.
    let build_tokens = if build {
        let builder = format_ident!("New{}", name);
        let error = format_ident!("New{}Error", name);
        let builder_name = builder.to_string();
        let struct_name = name.to_string();
        let generics = &item.generics;
        let fallible = plans.iter().any(|p| matches!(p.fill, Fill::Required));

        let builder_doc = format!("Builder for [`{name}`], created by [`{name}::build`].");
        let fields = plans.iter().map(|p| {
            let id = &p.ident;
            let st = p.store_ty();
            let doc = format!("Value of the `{id}` field, if provided.");
            quote! {
                #[doc = #doc]
                #id: ::core::option::Option<#st>,
            }
        });
        let nones = plans.iter().map(|p| {
            let id = &p.ident;
            quote! { #id: ::core::option::Option::None, }
        });
        let setters = plans.iter().map(|p| {
            let id = &p.ident;
            let st = p.store_ty();
            let doc = format!("Sets the `{id}` field.");
            quote! {
                #[doc = #doc]
                #[allow(dead_code)]
                #vis fn #id(mut self, value: #st) -> Self {
                    self.#id = ::core::option::Option::Some(value);
                    self
                }
            }
        });
        let inits = plans.iter().map(|p| {
            let id = &p.ident;
            let expr = match &p.fill {
                Fill::Optional => quote!(self.#id),
                Fill::Default => quote!(self.#id.unwrap_or_default()),
                Fill::Expr(e) => quote! {
                    match self.#id {
                        ::core::option::Option::Some(value) => value,
                        ::core::option::Option::None => (#e),
                    }
                },
                Fill::Required => {
                    let field_name = id.to_string();
                    quote! {
                        match self.#id {
                            ::core::option::Option::Some(value) => value,
                            ::core::option::Option::None => {
                                return ::core::result::Result::Err(#error::new(#field_name));
                            }
                        }
                    }
                }
            };
            quote! { #id: #expr, }
        });

        let finish = if fallible {
            quote! {
                /// Finishes the builder; fails if a required field is missing.
                #[allow(dead_code)]
                #vis fn finish(self) -> ::core::result::Result<#name #ty_g, #error> {
                    ::core::result::Result::Ok(#name { #(#inits)* })
                }
            }
        } else {
            quote! {
                /// Finishes the builder.
                #[allow(dead_code)]
                #vis fn finish(self) -> #name #ty_g {
                    #name { #(#inits)* }
                }
            }
        };

        let error_tokens = if fallible {
            let error_doc =
                format!("Error returned when a required field of [`{name}`] was not provided.");
            quote! {
                #[doc = #error_doc]
                #[allow(dead_code)]
                #[derive(Debug, Clone, Copy, PartialEq, Eq)]
                #vis struct #error {
                    field: &'static str,
                }

                #[allow(dead_code)]
                impl #error {
                    /// Creates the error for the given field.
                    fn new(field: &'static str) -> Self {
                        Self { field }
                    }

                    /// Name of the missing field.
                    #vis fn field(&self) -> &'static str {
                        self.field
                    }
                }

                impl ::core::fmt::Display for #error {
                    fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                        ::core::write!(
                            f,
                            "required field `{}` of `{}` was not provided",
                            self.field,
                            #struct_name,
                        )
                    }
                }

                impl ::core::error::Error for #error {}
            }
        } else {
            quote!()
        };

        quote! {
            #[doc = #builder_doc]
            #[allow(dead_code)]
            #vis struct #builder #generics #where_c {
                #(#fields)*
            }

            impl #impl_g ::core::default::Default for #builder #ty_g #where_c {
                fn default() -> Self {
                    Self { #(#nones)* }
                }
            }

            impl #impl_g ::core::fmt::Debug for #builder #ty_g #where_c {
                fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                    f.debug_struct(#builder_name).finish_non_exhaustive()
                }
            }

            impl #impl_g #builder #ty_g #where_c {
                #(#setters)*
                #finish
            }

            impl #impl_g #name #ty_g #where_c {
                /// Starts building a value of this type.
                #[allow(dead_code)]
                #vis fn build() -> #builder #ty_g {
                    ::core::default::Default::default()
                }
            }

            #error_tokens
        }
    } else {
        quote!()
    };

    Ok(quote! {
        #item
        #accessor_impl
        #build_tokens
    })
}

/// Implements `Pod` for a struct after checking, at compile time, that doing
/// so is sound.
///
/// Requirements, each reported as a compile error:
///
/// * the item is a struct (named, tuple or unit) without generics;
/// * it has `#[repr(C)]` or `#[repr(transparent)]`;
/// * every field type implements `Pod`;
/// * the struct has no padding: its size equals the sum of its field sizes.
///
/// The expansion is `unsafe impl ::gpux::Pod for Type {}` plus the checks. If
/// the trait lives elsewhere (for example inside `gpux-core`), name the crate
/// with `#[pod(crate = path)]`. The generated `unsafe impl` carries
/// `#[allow(unsafe_code)]`, which cannot override `#![forbid(unsafe_code)]`.
///
/// ```ignore
/// #[repr(C)]
/// #[derive(Clone, Copy, Pod)]
/// struct Particle {
///     position: [f32; 2],
///     velocity: [f32; 2],
/// }
/// ```
///
/// # Rejected input
///
/// The examples below use a stand-in trait named through `#[pod(crate = ..)]`.
///
/// Without a `repr`, the layout is not guaranteed:
///
/// ```compile_fail
/// # use gpux_macros::Pod;
/// # mod fake {
/// #     pub unsafe trait Pod: Copy + 'static {}
/// #     unsafe impl Pod for u32 {}
/// # }
/// #[derive(Clone, Copy, Pod)]
/// #[pod(crate = fake)]
/// struct NoRepr {
///     a: u32,
/// }
/// ```
///
/// Padding is rejected:
///
/// ```compile_fail
/// # use gpux_macros::Pod;
/// # mod fake {
/// #     pub unsafe trait Pod: Copy + 'static {}
/// #     unsafe impl Pod for u8 {}
/// #     unsafe impl Pod for u32 {}
/// # }
/// #[repr(C)]
/// #[derive(Clone, Copy, Pod)]
/// #[pod(crate = fake)]
/// struct Padded {
///     a: u8,
///     b: u32,
/// }
/// ```
///
/// Every field must be `Pod`:
///
/// ```compile_fail
/// # use gpux_macros::Pod;
/// # mod fake {
/// #     pub unsafe trait Pod: Copy + 'static {}
/// #     unsafe impl Pod for u32 {}
/// # }
/// #[repr(C)]
/// #[derive(Clone, Copy, Pod)]
/// #[pod(crate = fake)]
/// struct HasBool {
///     a: u32,
///     b: bool,
/// }
/// ```
///
/// Generic types are rejected:
///
/// ```compile_fail
/// # use gpux_macros::Pod;
/// # mod fake {
/// #     pub unsafe trait Pod: Copy + 'static {}
/// #     unsafe impl Pod for u32 {}
/// # }
/// #[repr(C)]
/// #[derive(Clone, Copy, Pod)]
/// #[pod(crate = fake)]
/// struct Generic<T>(T);
/// ```
///
/// Only structs are supported:
///
/// ```compile_fail
/// # use gpux_macros::Pod;
/// # mod fake {
/// #     pub unsafe trait Pod: Copy + 'static {}
/// # }
/// #[repr(u32)]
/// #[derive(Clone, Copy, Pod)]
/// #[pod(crate = fake)]
/// enum Choice {
///     A,
///     B,
/// }
/// ```
#[proc_macro_derive(Pod, attributes(pod))]
pub fn derive_pod(input: TokenStream) -> TokenStream {
    match expand_pod(input.into()) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

/// Implementation of [`derive_pod`] over `proc_macro2` types.
fn expand_pod(input: TokenStream2) -> syn::Result<TokenStream2> {
    let item = match syn::parse2::<Item>(input)? {
        Item::Struct(item) => item,
        other => {
            return Err(syn::Error::new_spanned(
                other,
                "#[derive(Pod)] supports only structs",
            ));
        }
    };
    if !item.generics.params.is_empty() {
        return Err(syn::Error::new_spanned(
            &item.generics,
            "#[derive(Pod)] does not support generic types",
        ));
    }

    let mut krate: Path = syn::parse_quote!(::gpux);
    let mut has_repr = false;
    for attr in &item.attrs {
        if attr.path().is_ident("pod") {
            attr.parse_nested_meta(|meta| {
                if meta.path.is_ident("crate") {
                    krate = meta.value()?.parse()?;
                    Ok(())
                } else {
                    Err(meta.error("unknown `pod` option; expected `crate = path`"))
                }
            })?;
        } else if attr.path().is_ident("repr") {
            attr.parse_nested_meta(|meta| {
                if meta.path.is_ident("C") || meta.path.is_ident("transparent") {
                    has_repr = true;
                }
                if meta.input.peek(syn::token::Paren) {
                    let content;
                    syn::parenthesized!(content in meta.input);
                    let _: TokenStream2 = content.parse()?;
                }
                Ok(())
            })?;
        }
    }
    if !has_repr {
        return Err(syn::Error::new_spanned(
            &item.ident,
            "#[derive(Pod)] requires #[repr(C)] or #[repr(transparent)]",
        ));
    }

    let name = &item.ident;
    let tys: Vec<&Type> = item.fields.iter().map(|f| &f.ty).collect();
    let message = format!(
        "`{name}` has padding bytes; add explicit padding fields (repr(C) keeps field order)"
    );
    Ok(quote! {
        const _: () = {
            #[allow(dead_code)]
            fn assert_fields_are_pod() {
                fn assert_pod<T: #krate::Pod>() {}
                #( assert_pod::<#tys>(); )*
            }
            ::core::assert!(
                ::core::mem::size_of::<#name>() == 0 #( + ::core::mem::size_of::<#tys>() )*,
                #message,
            );
        };

        #[allow(unsafe_code)]
        unsafe impl #krate::Pod for #name {}
    })
}

/// Expands a builder invocation into a chain of setter calls.
///
/// Syntax:
///
/// ```ignore
/// build!(StructureName; foo = bar, baz = qux)
/// ```
///
/// Expands to:
///
/// ```ignore
/// StructureName::build().foo(bar).baz(qux).finish()
/// ```
#[proc_macro]
pub fn build(input: TokenStream) -> TokenStream {
    match expand_build(input.into()) {
        Ok(tokens) => tokens.into(),
        Err(err) => err.to_compile_error().into(),
    }
}

/// One named builder argument.
struct BuildArg {
    /// Name of the builder setter.
    field: Ident,
    /// Expression passed to the setter.
    value: Expr,
}

/// Parsed input of the `build!` macro.
struct BuildInput {
    /// Type whose builder should be constructed.
    structure: Path,
    /// Setter calls to apply in order.
    args: Punctuated<BuildArg, Token![,]>,
}

impl Parse for BuildArg {
    /// Parses one `field = expression` argument.
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let field = input.parse()?;
        input.parse::<Token![=]>()?;
        let value = input.parse()?;

        Ok(Self { field, value })
    }
}

impl Parse for BuildInput {
    /// Parses `StructureName; field = value, ...`.
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let structure = input.parse()?;
        input.parse::<Token![;]>()?;

        let args = Punctuated::<BuildArg, Token![,]>::parse_terminated(input)?;

        Ok(Self { structure, args })
    }
}

/// Generates the builder invocation and its setter chain.
fn expand_build(input: TokenStream2) -> syn::Result<TokenStream2> {
    let input = syn::parse2::<BuildInput>(input)?;

    let structure = input.structure;
    let setters = input.args.iter().map(|arg| {
        let field = &arg.field;
        let value = &arg.value;

        quote! {
            .#field(#value)
        }
    });

    Ok(quote! {
        #structure::build()
            #(#setters)*
            .finish()
    })
}
