# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.5.1](https://github.com/SunDoge/onyxrt/compare/onyxrt-sys-v0.5.0...onyxrt-sys-v0.5.1) - 2026-12-25

### Other

- manage ONNX Runtime headers and shared libraries with anvix

## [0.5.0](https://github.com/SunDoge/onyxrt/compare/onyxrt-sys-v0.4.0...onyxrt-sys-v0.5.0) - 2026-11-18

### Added

- [**breaking**] expose ORT 1.32 device and compile APIs

## [0.4.0](https://github.com/SunDoge/onyxrt/compare/onyxrt-sys-v0.3.0...onyxrt-sys-v0.4.0) - 2026-11-17

### Added

- [**breaking**] update ONNX Runtime bindings to 1.32

## [0.3.0](https://github.com/SunDoge/onyxrt/compare/onyxrt-sys-v0.2.0...onyxrt-sys-v0.3.0) - 2026-11-15

### Fixed

- eliminate denied Cargo warnings

## [0.2.0](https://github.com/SunDoge/onyxrt/compare/onyxrt-sys-v0.1.1...onyxrt-sys-v0.2.0) - 2026-11-12

### Added

- expand tensor memory support
- [**breaking**] split value ownership and add DLPack export

### Changed

- update generated bindings and the minimum runtime to ONNX Runtime 1.31.1

## [0.1.1](https://github.com/SunDoge/onyxrt/releases/tag/onyxrt-sys-v0.1.1) - 2026-11-12

### Other

- publish the initial crates.io release

## [0.1.0](https://github.com/SunDoge/onyxrt/releases/tag/onyxrt-sys-v0.1.0) - 2026-11-12

### Added

- make values framework-agnostic
- make session configuration reusable
- expand advanced inference APIs
- extend low-level runtime API
- add low-level runtime values
- add ONNX Runtime bindings

### Fixed

- preserve native paths in generated bindings

### Other

- stabilize cross-platform release checks
- align license with ONNX Runtime
- configure git-only releases
- expose namespaced runtime APIs
- modularize dynamic runtime bindings
- generate ONNX Runtime bindings
