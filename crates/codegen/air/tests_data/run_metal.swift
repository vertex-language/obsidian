// Runs one kernel of a .metallib on the system GPU and prints its buffers.
//
//   run_metal LIB KERNEL THREADS GROUP ARG...
//
// ARG is one of:
//   buf:f32:1,2,3   a device buffer holding these values (also buf:i32)
//   zero:f32:N      a device buffer of N zeros (also zero:i32)
//   val:i32:5       a scalar, passed with setBytes (also val:f32)
//   group:N         N bytes of threadgroup memory (setThreadgroupMemoryLength)
//
// Prints `argI: v,v,...` for each buffer after the dispatch. Exits non-zero with a message
// if the library, the pipeline (Apple's compiler run over the AIR) or the dispatch fails.

import Foundation
import Metal

func fail(_ msg: String) -> Never {
    FileHandle.standardError.write((msg + "\n").data(using: .utf8)!)
    exit(1)
}

let args = CommandLine.arguments
guard args.count >= 5 else { fail("usage: run_metal LIB KERNEL THREADS GROUP ARG...") }
guard let device = MTLCreateSystemDefaultDevice() else { fail("no Metal device") }

let library: MTLLibrary
do {
    library = try device.makeLibrary(URL: URL(fileURLWithPath: args[1]))
} catch {
    fail("makeLibrary: \(error)")
}
guard let fn = library.makeFunction(name: args[2]) else {
    fail("no function \(args[2]) in \(library.functionNames)")
}
let pipeline: MTLComputePipelineState
do {
    pipeline = try device.makeComputePipelineState(function: fn)
} catch {
    fail("pipeline: \(error)")
}
let threads = Int(args[3])!
let group = Int(args[4])!

guard let queue = device.makeCommandQueue(),
      let cmd = queue.makeCommandBuffer(),
      let enc = cmd.makeComputeCommandEncoder() else { fail("no command encoder") }
enc.setComputePipelineState(pipeline)

var buffers: [(Int, String, MTLBuffer, Int)] = []
var index = 0
var groupIndex = 0
for spec in args[5...] {
    let parts = spec.split(separator: ":", maxSplits: 2).map(String.init)
    switch parts[0] {
    case "buf", "zero":
        let ty = parts[1]
        var bytes: [UInt8] = []
        var count = 0
        if parts[0] == "zero" {
            count = Int(parts[2])!
            bytes = [UInt8](repeating: 0, count: count * 4)
        } else {
            for v in parts[2].split(separator: ",") {
                if ty == "f32" {
                    withUnsafeBytes(of: Float(String(v))!) { bytes += $0 }
                } else {
                    withUnsafeBytes(of: Int32(String(v))!) { bytes += $0 }
                }
                count += 1
            }
        }
        let buf = device.makeBuffer(bytes: bytes, length: max(bytes.count, 4), options: .storageModeShared)!
        enc.setBuffer(buf, offset: 0, index: index)
        buffers.append((index, ty, buf, count))
        index += 1
    case "val":
        if parts[1] == "f32" {
            var v = Float(parts[2])!
            enc.setBytes(&v, length: 4, index: index)
        } else {
            var v = Int32(parts[2])!
            enc.setBytes(&v, length: 4, index: index)
        }
        index += 1
    case "group":
        enc.setThreadgroupMemoryLength(Int(parts[1])!, index: groupIndex)
        groupIndex += 1
    default:
        fail("bad argument \(spec)")
    }
}
enc.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: group, height: 1, depth: 1))
enc.endEncoding()
cmd.commit()
cmd.waitUntilCompleted()
if let err = cmd.error { fail("dispatch: \(err)") }

for (i, ty, buf, count) in buffers {
    var out: [String] = []
    if ty == "f32" {
        let p = buf.contents().bindMemory(to: Float.self, capacity: count)
        for k in 0..<count { out.append(String(p[k])) }
    } else {
        let p = buf.contents().bindMemory(to: Int32.self, capacity: count)
        for k in 0..<count { out.append(String(p[k])) }
    }
    print("arg\(i): " + out.joined(separator: ","))
}
