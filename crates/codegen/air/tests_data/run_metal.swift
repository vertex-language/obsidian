// Runs one kernel of a .metallib on the system GPU and prints its buffers.
//
//   run_metal LIB KERNEL THREADS GROUP ARG...
//
// ARG is one of:
//   buf:f32:1,2,3   a device buffer holding these values (also buf:i32)
//   zero:f32:N      a device buffer of N zeros (also zero:i32)
//   val:i32:5       a scalar, passed with setBytes (also val:f32, val:f16, val:i64)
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
guard args.count >= 5 else { fail("usage: run_metal LIB KERNEL THREADS GROUP ARG... | run_metal --render LIB VERT FRAG W H") }
guard let device = MTLCreateSystemDefaultDevice() else { fail("no Metal device") }

if args[1] == "--render" {
    guard args.count >= 7 else { fail("usage: run_metal --render LIB VERT FRAG W H") }
    let library: MTLLibrary
    do { library = try device.makeLibrary(URL: URL(fileURLWithPath: args[2])) } catch { fail("makeLibrary: \(error)") }
    guard let vf = library.makeFunction(name: args[3]) else { fail("no vertex function \(args[3])") }
    guard let ff = library.makeFunction(name: args[4]) else { fail("no fragment function \(args[4])") }
    let w = Int(args[5])!, h = Int(args[6])!
    let pdesc = MTLRenderPipelineDescriptor()
    pdesc.vertexFunction = vf
    pdesc.fragmentFunction = ff
    pdesc.colorAttachments[0].pixelFormat = .rgba32Float
    let pipeline: MTLRenderPipelineState
    do { pipeline = try device.makeRenderPipelineState(descriptor: pdesc) } catch { fail("renderPipeline: \(error)") }
    let tdesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: w, height: h, mipmapped: false)
    tdesc.usage = [.renderTarget, .shaderRead]
    tdesc.storageMode = .shared
    let rt = device.makeTexture(descriptor: tdesc)!
    let rpd = MTLRenderPassDescriptor()
    rpd.colorAttachments[0].texture = rt
    rpd.colorAttachments[0].loadAction = .clear
    rpd.colorAttachments[0].storeAction = .store
    rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
    guard let queue = device.makeCommandQueue(),
          let cmd = queue.makeCommandBuffer(),
          let enc = cmd.makeRenderCommandEncoder(descriptor: rpd) else { fail("no render encoder") }
    enc.setRenderPipelineState(pipeline)
    enc.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    enc.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()
    if let err = cmd.error { fail("render: \(err)") }
    var pixels = [Float](repeating: 0, count: w * h * 4)
    rt.getBytes(&pixels, bytesPerRow: w * 16, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
    print("pixels: " + pixels.map { String($0) }.joined(separator: ","))
    exit(0)
}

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
var textures: [(Int, String, MTLTexture, Int, Int)] = []
var index = 0
var groupIndex = 0
var texIndex = 0
var samplerIndex = 0
for spec in args[5...] {
    let parts = spec.split(separator: ":", maxSplits: 2).map(String.init)
    switch parts[0] {
    case "buf", "zero":
        let ty = parts[1]
        var bytes: [UInt8] = []
        var count = 0
        if parts[0] == "zero" {
            count = Int(parts[2])!
            let elemSize = (ty == "i64" || ty == "u64") ? 8 : ((ty == "f16" || ty == "u16") ? 2 : 4)
            bytes = [UInt8](repeating: 0, count: count * elemSize)
        } else {
            for v in parts[2].split(separator: ",") {
                if ty == "f32" {
                    withUnsafeBytes(of: Float(String(v))!) { bytes += $0 }
                } else if ty == "f16" {
                    withUnsafeBytes(of: Float16(String(v))!) { bytes += $0 }
                } else if ty == "u16" {
                    withUnsafeBytes(of: UInt16(String(v))!) { bytes += $0 }
                } else if ty == "i64" {
                    withUnsafeBytes(of: Int64(String(v))!) { bytes += $0 }
                } else if ty == "u64" {
                    withUnsafeBytes(of: UInt64(String(v))!) { bytes += $0 }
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
        } else if parts[1] == "f16" {
            var v = Float16(parts[2])!
            enc.setBytes(&v, length: 2, index: index)
        } else if parts[1] == "i64" {
            var v = Int64(parts[2])!
            enc.setBytes(&v, length: 8, index: index)
        } else {
            var v = Int32(parts[2])!
            enc.setBytes(&v, length: 4, index: index)
        }
        index += 1
    case "group":
        enc.setThreadgroupMemoryLength(Int(parts[1])!, index: groupIndex)
        groupIndex += 1
    case "tex2d_f32":
        let dims = parts[1].split(separator: "x").map { Int($0)! }
        let (w, h) = (dims[0], dims[1])
        let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: w, height: h, mipmapped: false)
        td.usage = [.shaderRead, .shaderWrite]
        td.storageMode = .shared
        let tex = device.makeTexture(descriptor: td)!
        var vals: [Float] = parts[2] == "zero"
            ? [Float](repeating: 0, count: w * h * 4)
            : parts[2].split(separator: ",").map { Float(String($0))! }
        tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: &vals, bytesPerRow: w * 16)
        enc.setTexture(tex, index: texIndex)
        textures.append((texIndex, "f32", tex, w, h))
        texIndex += 1
    case "tex2d_u32":
        let dims = parts[1].split(separator: "x").map { Int($0)! }
        let (w, h) = (dims[0], dims[1])
        let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Uint, width: w, height: h, mipmapped: false)
        td.usage = [.shaderRead, .shaderWrite, .pixelFormatView]
        td.storageMode = .shared
        let tex = device.makeTexture(descriptor: td)!
        var vals: [UInt32] = parts[2] == "zero"
            ? [UInt32](repeating: 0, count: w * h)
            : parts[2].split(separator: ",").map { UInt32(String($0))! }
        tex.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: &vals, bytesPerRow: w * 4)
        enc.setTexture(tex, index: texIndex)
        textures.append((texIndex, "u32", tex, w, h))
        texIndex += 1
    case "sampler":
        let sd = MTLSamplerDescriptor()
        sd.minFilter = .nearest
        sd.magFilter = .nearest
        sd.sAddressMode = .clampToEdge
        sd.tAddressMode = .clampToEdge
        let samp = device.makeSamplerState(descriptor: sd)!
        enc.setSamplerState(samp, index: samplerIndex)
        samplerIndex += 1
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
    } else if ty == "f16" {
        let p = buf.contents().bindMemory(to: Float16.self, capacity: count)
        for k in 0..<count { out.append(String(Float(p[k]))) }
    } else if ty == "u16" {
        let p = buf.contents().bindMemory(to: UInt16.self, capacity: count)
        for k in 0..<count { out.append(String(p[k])) }
    } else if ty == "i64" {
        let p = buf.contents().bindMemory(to: Int64.self, capacity: count)
        for k in 0..<count { out.append(String(p[k])) }
    } else if ty == "u64" {
        let p = buf.contents().bindMemory(to: UInt64.self, capacity: count)
        for k in 0..<count { out.append(String(p[k])) }
    } else {
        let p = buf.contents().bindMemory(to: Int32.self, capacity: count)
        for k in 0..<count { out.append(String(p[k])) }
    }
    print("arg\(i): " + out.joined(separator: ","))
}
for (i, ty, tex, w, h) in textures {
    if ty == "f32" {
        var vals = [Float](repeating: 0, count: w * h * 4)
        tex.getBytes(&vals, bytesPerRow: w * 16, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        print("tex\(i): " + vals.map { String($0) }.joined(separator: ","))
    } else {
        var vals = [UInt32](repeating: 0, count: w * h)
        tex.getBytes(&vals, bytesPerRow: w * 4, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        print("tex\(i): " + vals.map { String($0) }.joined(separator: ","))
    }
}
