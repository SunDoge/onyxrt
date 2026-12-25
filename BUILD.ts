import { native } from "anvix/native";
import { target } from "anvix/platform";

const version = "1.32.0";
const packages: Record<string, [string, string]> = {
  "x86_64-unknown-linux-gnu": ["linux-x64", "bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503"],
  "aarch64-unknown-linux-gnu": ["linux-aarch64", "81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939"],
  "aarch64-apple-darwin": ["osx-arm64", "8ddca23f532b9d4fbb279ba9b08dab6c0ac94fdc9aec2eb44a1db7049216c043"],
  "x86_64-pc-windows-msvc": ["win-x64", "aaa1d04fcf86bd31e84b90bc0cbde80e632bd0720dcc5d8ba05c4fe45c09d127"],
  "aarch64-pc-windows-msvc": ["win-arm64", "5eacf4eb3bee0cc99e280ddef563c90c561de61b1e08809fe648922326e3ce50"],
};
const source = packages[target.triple];
if (!source) throw Error(`No ONNX Runtime SDK for ${target.triple}`);
const [platform, sha256] = source;
const prefix = `onnxruntime-${platform}-${version}`;
const windows = target.os === "windows";
const sdk = native.prebuilt({
  name: "onnxruntime",
  version,
  sources: {
    [target.triple]: {
      urls: [`https://github.com/microsoft/onnxruntime/releases/download/v${version}/${prefix}.${windows ? "zip" : "tgz"}`],
      sha256,
      format: windows ? "zip" : "tar.gz",
    },
  },
  stripPrefix: prefix,
  includes: ["include"],
});

sdk.file({
  name: "ort-dylib",
  path: windows ? "lib/onnxruntime.dll" : target.os === "macos"
    ? `lib/libonnxruntime.${version}.dylib`
    : `lib/libonnxruntime.so.${version}`,
});
