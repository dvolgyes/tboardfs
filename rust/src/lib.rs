//! Library view of the binary modules, built only for `cargo fuzz`.
#![cfg(fuzzing)]
#![allow(dead_code)]

mod custom_scalars;
mod detach;
mod disk_index;
mod embedded_archive;
mod embedded_native;
mod event;
mod float_text;
mod graph_proto;
mod histogram;
mod hparams;
mod keras_graph;
mod logging;
mod mesh;
mod mount;
mod name;
mod open3d;
mod pr_curve;
mod profile_text;
mod record;
mod run_metadata;
mod scalar;
mod source;
mod table;
mod tensor;
mod text;
mod view;
mod visual;

pub mod fuzz;
