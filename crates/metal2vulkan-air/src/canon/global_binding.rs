//! MSL 3.2 program-scope resource bindings (`!air.global_bindings`) promoted to entry parameters.
//!
//! Each `!{!"air.global_binding", ptr @global, !{i32 -1, !"air.texture" | ..., ...}}` binds a
//! program-scope global variable to a resource slot. Inside the shader body, uses appear as
//! `load <handle_ty>, ptr addrspace(2) @global`. Promoting each referenced global to an appended
//! entry parameter with its decoded `ParamBinding` lets the rest of the compiler lower it
//! identically to an explicit entry-point resource parameter.

use crate::abi::{GlobalBinding, ParamBinding};
use crate::budget::Meter;
use crate::error::Error;
use crate::ir::{ArgIdx, Body, Const, FuncId, GlobalId, InstKind, ModuleParts, TypeId, Value};

use super::rewrite::{append_params, apply, scoped, BodyEdit};

fn loaded_global(parts: &ModuleParts, kind: &InstKind) -> Option<GlobalId> {
    let InstKind::Load {
        ptr: Value::Const(c),
        ..
    } = kind
    else {
        return None;
    };
    match parts.consts.get(*c).map(|k| &k.value) {
        Some(Const::GlobalAddr(g)) => Some(*g),
        _ => None,
    }
}

pub(super) fn expand(
    body: Body,
    parts: &mut ModuleParts,
    func: FuncId,
    global_bindings: &[GlobalBinding],
    m: &mut Meter,
) -> Result<(Body, Vec<ParamBinding>), Error> {
    if global_bindings.is_empty() {
        return Ok((body, Vec::new()));
    }
    let mut used: Vec<(GlobalId, TypeId, usize)> = Vec::new();
    for (_, inst) in body.insts.iter() {
        m.tick(1)?;
        let Some(gid) = loaded_global(parts, &inst.kind) else {
            continue;
        };
        let Some(gb_idx) = global_bindings.iter().position(|gb| gb.global == gid) else {
            continue;
        };
        if !used.iter().any(|&(g, _, _)| g == gid) {
            used.push((gid, inst.ty, gb_idx));
        }
    }
    if used.is_empty() {
        return Ok((body, Vec::new()));
    }
    let tys: Vec<TypeId> = used.iter().map(|&(_, ty, _)| ty).collect();
    let first = append_params(parts, func, &tys, m)?;
    let param_for = |gid: GlobalId| -> Option<u32> {
        let at = used.iter().position(|&(g, _, _)| g == gid)?;
        first.checked_add(u32::try_from(at).ok()?)
    };
    let out = scoped(m, |m, held| {
        let mut edit = BodyEdit::keep_all(&body, m, held)?;
        for (i, inst) in body.insts.iter() {
            m.tick(1)?;
            let Some(gid) = loaded_global(parts, &inst.kind) else {
                continue;
            };
            let Some(p) = param_for(gid) else {
                continue;
            };
            edit.replace(i, Value::Arg(ArgIdx::new(p)));
        }
        apply(&body, &edit, &|c| c, m)
    })?;
    let mut bindings = Vec::new();
    m.reserve(&mut bindings, used.len())?;
    for (at, &(_, _, gb_idx)) in used.iter().enumerate() {
        let Some(gb) = global_bindings.get(gb_idx) else {
            continue;
        };
        let Some(param) = u32::try_from(at).ok().and_then(|o| first.checked_add(o)) else {
            continue;
        };
        let mut b = gb.binding.clone();
        b.param = param;
        bindings.push(b);
    }
    Ok((out, bindings))
}
