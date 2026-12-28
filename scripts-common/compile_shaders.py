
import argparse
import multiprocessing
import os
import re
import signal
import string
import subprocess
import sys
import time
import threading
import zlib
import ctypes
import hashlib
import compress_shader_package
import depfile
import shader_cache

report_lock = threading.Lock()
task_lock = threading.Lock()
terminate = False

def sigint_handler(signal, frame):
    global terminate
    terminate = True

signal.signal(signal.SIGINT, sigint_handler)

parser = argparse.ArgumentParser(description='Compiles DXVK-RT shaders.')
parser.add_argument('-glslang', required=True, type=str, dest='glslang')
parser.add_argument('-slangc', required=True, type=str, dest='slangc')
parser.add_argument('-spirvtools', required=True, type=str, dest='spirvtools')
parser.add_argument('-input', required=False, type=str, dest='input', default='.')
parser.add_argument('-I', '-include', action='append', type=str, dest='includes', default=[])
parser.add_argument('-output', required=True, type=str, dest='output')
parser.add_argument('-force', action='store_true', dest='force')
parser.add_argument('-parallel', action='store_true', dest='parallel')
parser.add_argument('-binary', action='store_true', dest='binary')
parser.add_argument('-debug', action='store_true', dest='debug')
parser.add_argument('-only', required=False, type=str, dest='only',
                    help='File listing the shader names to compile, one per line. Out of date shaders not in it are left out of date.')
parser.add_argument('-debuginfo', action='store_true', dest='debuginfo')
parser.add_argument('-minify', nargs='?', const=0, default=None, type=int, choices=[0, 1], dest='minify',
                    help='Run spirv-opt on compiled shaders. 0: strips the debug info (default), 1: additionally applies -O optimization passes and renumbers ids for compression.')
parser.add_argument('-package', required=False, type=str, dest='package', default=None,
                    help='Packs all compiled .spv shaders and compresses the result into a package at this path.')
parser.add_argument('-blobcompress', required=False, type=str, dest='blobcompress', default=None,
                    help='Path to shader_blob_compress tool, used to compress the package.')
parser.add_argument('-packageheader', required=False, type=str, dest='packageheader', default=None,
                    help='Path of the generated header describing the package. Defaults to rtx_shaders.h in the output directory.')
parser.add_argument('-headersonly', required=False, type=str, dest='headersonly', default=None,
                    help='Writes only the headers a -package build includes, then this stamp file, and compiles nothing.')
args = parser.parse_args()

# The headers are empty with a package, so they do not need the compiled shaders. A separate build step writes them first,
# which lets the C++ compile while the shaders do.
emptyHeaders = bool(args.package or args.headersonly)

# Lower case, as the runtime looks these names up as file names and some differ from them in case.
onlyShaders = None
if args.only is not None:
    with open(args.only, 'r') as file:
        onlyShaders = {line.strip().lower() for line in file if line.strip()}

# The game loads about 130 of the 630 shaders; the rest are other settings of the same passes. A build that packs them
# compiles only the ones a game has loaded before: 455 that none did took 10 minutes of the build of 2026-12-28.
# The game compiles one that is missing when it asks for it (ShaderManager::compileMissingShader), which adds it here.
# REMIX_ALL_SHADERS=1 builds everything, as a package for another computer needs. So does deleting both lists.
usedShadersPath = os.path.join(args.output, 'used_shaders.txt')

def readUsedShaders():
    used = set()
    for path in [usedShadersPath, os.path.join(args.output, 'live_shaders.txt')]:
        if os.path.exists(path):
            with open(path, 'r') as file:
                used |= {line.strip().lower() for line in file if line.strip()}
    return used

usedShaders = readUsedShaders()
if onlyShaders is not None:
    with open(usedShadersPath, 'w') as file:
        file.write('\n'.join(sorted(usedShaders | onlyShaders)) + '\n')

# The build declares this header as an output of the shader compile target, so it has to be written exactly where the
# build expects it. Without a path the header lands next to the compiled shaders, which is only useful for manual runs.
packageHeaderPath = os.path.abspath(args.packageheader if args.packageheader else os.path.join(args.output, 'rtx_shaders.h'))

# Minification strips debug info, so it is disabled for debug builds.
if args.debug:
    args.minify = None

# Debug info is a separate additional compilation pass. Disable packaged shaders.
if args.debuginfo:
    args.minify = None
    args.package = None
    emptyHeaders = False
    args.blobcompress = None
    args.packageheader = None

# Set to True to generate Slang repro file when compiling shaders
generateSlangRepro = False

includePaths = ' '.join([f'-I{path}' for path in args.includes])
slangDll = os.path.join(os.path.dirname(args.slangc), 'slang.dll')

spirvOpt = os.path.join(args.spirvtools, 'spirv-opt')

# Flags for spirv-opt, which shrinks the SPIR-V produced by glslang or slang before it is written to the final output.
# The optimization pass list lives in spirv-opt.cfg next to this script. This list is collected from -O passes with some
# passes removed to make the final result stable on all supported architectures.
spirvOptConfig = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'spirv-opt.cfg')
useOptConfig = args.minify == 1
if useOptConfig and not os.path.isfile(spirvOptConfig):
    sys.exit(f'Error: spirv-opt config not found at {spirvOptConfig}')

spirvOptConfigFlag = f'-Oconfig="{spirvOptConfig}"' if useOptConfig else ''
# --canonicalize-ids only renumbers ids so that the package compresses better, and takes longer than compiling the shader
# (15 s against 11 s for integrate_indirect_miss), so only full minification does it.
spirvOptIdsFlag = '--canonicalize-ids' if useOptConfig else ''
spirvOptFlags = f' --target-env=vulkan1.2 --scalar-block-layout {spirvOptConfigFlag} --cfg-cleanup --unify-const --remove-duplicates --eliminate-dead-const {spirvOptIdsFlag} --strip-nonsemantic'

tools = [args.glslang, args.slangc, slangDll, __file__]
if args.minify is not None:
    if useOptConfig:
        tools.append(spirvOptConfig)
    tools.append(spirvOpt + ('.exe' if os.name == 'nt' else ''))
newestTool = max([os.path.getmtime(x) for x in tools])

# Note: -Os (Optimize Size) used here as while one might typically expect optimizing for size to comprimise speed optimizations,
# the glslang optimizer actually just enables more optimizations when this option is specified, meaning it is probably good to enable
# always (assuming that data wouldn't help the actual driver compiler at least, and we've observed it to make a slight speedup overall):
# https://github.com/KhronosGroup/glslang/blob/master/SPIRV/SpvTools.cpp#L213
glslangFlags = '--quiet --target-env vulkan1.2 -Os'

# Note: Debug is used for Debug and DebugOptimized currently, so it does not disable optimizations persay
# (as otherwise -Od should be passed and be mutually exclusive with -Os), just means to generate debug info.
if args.debug:
    glslangFlags += ' -g'

# Full debug info with embedded source for profilers. The output is too large to embed as C headers, so use it with -binary.
if args.debuginfo:
    glslangFlags += ' -gVS'
slangDebugFlags = '-g3 ' if args.debuginfo else ''

os.makedirs(args.output, exist_ok = True)

# The generated headers are empty with a package and hold the SPIR-V arrays without one,
# so they are discarded when package mode changes.
# Binary-only runs without a package do not generate headers and share the output directory,
# so they neither read nor update the mode.
def invalidateGeneratedHeaders():
    if args.binary and not emptyHeaders:
        return

    mode = 'package' if emptyHeaders else 'headers'
    modePath = os.path.join(args.output, '.header_mode')
    previousMode = None
    if os.path.exists(modePath):
        with open(modePath, 'r') as file:
            previousMode = file.read().strip()
    if previousMode == mode:
        return

    for name in os.listdir(args.output):
        stem, extension = os.path.splitext(name)
        isShaderHeader = extension == '.h' and os.path.exists(os.path.join(args.output, stem + '.spv'))
        if isShaderHeader or name == 'rtx_shaders.h':
            os.remove(os.path.join(args.output, name))
    if os.path.exists(packageHeaderPath):
        os.remove(packageHeaderPath)
    with open(modePath, 'w') as file:
        file.write(mode + '\n')

invalidateGeneratedHeaders()

def printFromThread(what):
    report_lock.acquire()
    print(what)
    report_lock.release()


class Task:
    outputs = []
    inputs = []
    commands = []
    customName = None
    seconds = 0     # Expected duration. The longest start first.

    def needsBuild(self):
        if args.force:
            return True

        mostRecentInput = None
        for input in self.inputs:
            if os.path.exists(input):
                inputTime = os.path.getmtime(input)
                if mostRecentInput is None:
                    mostRecentInput = inputTime
                else:
                    mostRecentInput = max(mostRecentInput, inputTime)
            else:
                return True

        oldestOutput = None
        for output in self.outputs:
            if os.path.exists(output):
                outputTime = os.path.getmtime(output)
                if oldestOutput is None:
                    oldestOutput = outputTime
                else:
                    oldestOutput = min(oldestOutput, outputTime)
            else:
                return True

        if mostRecentInput is None or oldestOutput is None:
            return True

        # Force rebuilds when a compiler or this script changes
        mostRecentInput = max(mostRecentInput, newestTool)

        return mostRecentInput > oldestOutput

    def build(self):
        buildStart = time.time()
        allCommandOutputs = ''
        commandName = ''

        for command in self.commands:
            #print(command)
            timeStart = time.time()

            if callable(command):
                # In-process steps return (exit code, output) and are named after the function.
                returnCode, combinedOutput = command()
                commandName = command.__name__
            else:
                process = subprocess.Popen(command, shell = True, stdout = subprocess.PIPE, stderr = subprocess.PIPE)
                out, err = process.communicate()
                returnCode = process.returncode
                commandName = os.path.basename(command.split(' ')[0])
                combinedOutput = (out + err).decode("utf-8").strip()

            duration = time.time() - timeStart
            printFromThread(f'[{duration:5.2f}s] {commandName}: {self.getName()}')

            if len(combinedOutput):
                if len(allCommandOutputs):
                    allCommandOutputs += '\n'
                allCommandOutputs += combinedOutput

            if returnCode != 0:
                # Convert the process exit code from uint32 to int32
                exitCode = ctypes.c_long(returnCode).value
                return (exitCode, allCommandOutputs, commandName)

        # A source saved while this ran may not be in the outputs, so date them from the start.
        # Otherwise they look newer than that source and stay out of date for good.
        for output in self.outputs:
            if os.path.exists(output):
                os.utime(output, (buildStart, buildStart))

        return (0, allCommandOutputs, commandName)


    def getName(self):
        if self.customName is not None:
            return self.customName
        if len(self.inputs):
            return os.path.basename(self.inputs[0])
        if len(self.outputs):
            return os.path.basename(self.outputs[0])
        return "<UnknownTask>"

shaderCache = shader_cache.Cache()
# A build compiles C++ at the same time, a live reload has only the game beside it.
memoryPool = shader_cache.Pool((2 if args.only else 4) << 30)
compilerHash = None

# Compiles a slang shader, unless the same preprocessed source was compiled with the same flags before.
# command writes destFile and depFile, postCommands then change destFile in place.
# recipe holds everything else the result depends on.
def createSlangStep(shaderName, inputFile, command, preprocessCommand, postCommands, recipe, destFile, depFile, useCache):
    def step():
        step.__name__ = 'slangc'
        key = None
        if useCache:
            started = time.time()
            process = subprocess.run(preprocessCommand, stdout = subprocess.PIPE, stderr = subprocess.DEVNULL)
            # The compile reports what is wrong with a source that does not preprocess.
            if process.returncode == 0:
                key = hashlib.sha256(f'{shader_cache.FORMAT}\n{compilerHash}\n{recipe}\n'.encode() + process.stdout).hexdigest()
                cached = shaderCache.get(key)
                if cached is not None:
                    dependencies = shader_cache.scan_dependencies(inputFile, args.includes)
                    with open(destFile, 'wb') as file:
                        file.write(cached)
                    shader_cache.write_depfile(depFile, destFile, dependencies)
                    step.__name__ = 'cached'
                    return (0, '')

        returnCode, output, seconds, peak = memoryPool.run(command, shaderCache.memory(shaderName),
                                                           shaderCache.seconds(shaderName), lambda: terminate)
        if returnCode != 0:
            return (returnCode, output)
        shaderCache.measured(shaderName, seconds, peak)

        for postCommand in postCommands:
            process = subprocess.run(postCommand, stdout = subprocess.PIPE, stderr = subprocess.STDOUT)
            output += process.stdout.decode('utf-8', errors = 'replace').strip()
            if process.returncode != 0:
                return (process.returncode, output)

        # A source saved in between may be in the result but not in the key.
        if key is not None:
            with open(depFile, 'r') as file:
                dependencies = depfile.parse(file.readlines(), destFile)
            if dependencies and all(os.path.getmtime(x) < started for x in dependencies):
                with open(destFile, 'rb') as file:
                    shaderCache.put(key, file.read())
        return (0, output)
    return step

def runTasks(tasks):
    global terminate
    while True:
        if terminate:
            break

        task = None

        task_lock.acquire()
        tasksLeft = len(tasks)
        if tasksLeft > 0:
            task = tasks[0]
            del tasks[0]
        task_lock.release()

        if task is None:
            break
            
        # Inputs of dependent tasks may be produced by earlier ones, so the check happens here.
        if not task.needsBuild():
            continue

        # Workaround for occasional crashes of slangc.exe on the build farm
        # Not necessary anymore
        maxAttempts = 1
        for attempt in range(maxAttempts):
            try:
                exitCode, output, lastCommand = task.build()
            except:
                terminate = True
                raise

            if len(output):
                printFromThread(f'\n{lastCommand} output for {task.getName()}:\n{output}')

            elif exitCode != 0:
                printFromThread(f'\n{lastCommand} exited with code {exitCode} and no output for {task.getName()}, possibly crashed (attempt {attempt+1}/{maxAttempts}).')

                if (exitCode == 1) and (attempt < maxAttempts - 1):
                    continue
            break

        if exitCode != 0:
            terminate = True

def getShaderName(inputFile):
    return os.path.splitext(os.path.basename(inputFile))[0]


def createBasicTask(inputFile, destFile, targetName, depFile):
    task = Task()
    try:
        lines = open(depFile, 'r').readlines()
        task.inputs = depfile.parse(lines, targetName)
    except:
        task.inputs = []
    task.outputs = [destFile, depFile]
    return task

def createGlslangTask(inputFile):
    shaderName = getShaderName(inputFile)
    destExtension = '.spv' if args.binary else '.h'
    destFile = os.path.join(args.output, shaderName + destExtension)
    headerFile = os.path.join(args.output, shaderName + '.h')
    depFile = os.path.join(args.output, shaderName + ".d")
    spvFile = os.path.join(args.output, shaderName + '.spv')

    task = createBasicTask(inputFile, destFile, spvFile, depFile)

    # NOTE: rebuild shader if its SPV file or header is missing
    for output in [spvFile, headerFile]:
        if (output != headerFile or not (args.binary or args.package)) and output not in task.outputs:
            task.outputs.append(output)

    task.commands = [
        f'{args.glslang} {glslangFlags} {includePaths} -V -o {spvFile} --depfile {depFile} {inputFile}'
    ]

    if args.minify is not None:
        task.commands.append(f'{spirvOpt} {spirvOptFlags} {spvFile} -o {spvFile}')

    # With a package the shaders are loaded from it, see writeEmptyHeaders.
    if not args.binary and not args.package:
        script_dir = os.path.dirname(os.path.realpath(__file__))
        shader_xxd = os.path.join(script_dir, 'shader_xxd.py')
        task.commands.append(f'"{sys.executable}" {shader_xxd} -i {spvFile} -o {headerFile}')

    return task

def createSlangTask(inputFile, variantSpec):
    # Ensure slang runs validation
    os.environ['SLANG_RUN_SPIRV_VALIDATION'] = '1'

    inputName, inputType = os.path.splitext(getShaderName(inputFile))
    variantName, variantType = os.path.splitext(variantSpec[0])

    variantDefines = ' '.join([f'-D{x}' for x in variantSpec[1:]])
    destFile = os.path.join(args.output, variantName + ".spv")
    headerFile = os.path.join(args.output, variantName + ".h")
    depFile = os.path.join(args.output, variantName + ".d")

    # Create task to resolve dep file for the compiler output (.spv)
    task = createBasicTask(inputFile, destFile, destFile, depFile)

    if variantName != inputName:
        task.customName = f'{os.path.basename(inputFile)} ({variantName})'

    # NV-DXVK [perf]: DO NOT add -O3 here. Tried and reverted.
    #
    # slangc accepts -O0..-O3 and this command passes none, so shaders compile at
    # the default (level 1) while the glslang path above passes -Os. That asymmetry
    # looked like the reason gbuffer_rayquery pins at Register Count=255. It is not:
    #   - with -O3 the register count stayed at 255 and Binary Size went 793088 ->
    #     802176, i.e. very slightly LARGER. Optimization level is not the lever.
    #   - worse, -O3 hung the GPU on the first frame that actually ran the RT branch
    #     (game reached frame 718, then [Perf.Query] shows the game spinning on its
    #     own fence at 100% not-ready forever, and zero [Perf.GpuPass] lines).
    #
    # If revisiting, -O2 is the untested middle ground, but the register evidence
    # says there is nothing to gain.
    command1 = f'{args.slangc} -entry main -target spirv -zero-initialize -emit-spirv-directly -verbose-paths {includePaths} ' \
            + f'-depfile {depFile} {inputFile} -D__SLANG__ {variantDefines} ' \
            + f'-matrix-layout-column-major ' \
            + f'-Wno-30081 ' \
            + slangDebugFlags

    # Add SER capability only for variants that use Shader Execution Reordering
    if 'RT_SHADER_EXECUTION_REORDERING' in variantSpec:
        command1 += f'-capability spvShaderInvocationReorderNV '

    # NV-DXVK: declare capabilities slang would otherwise auto-promote with
    # `warning 41012: entry point 'main' uses additional capabilities ...`.
    # Declaring them up-front silences the noise and makes the SPIR-V profile
    # explicit. All names are from `slangc -h` capability list.
    command1 += f'-capability spvDerivativeControl '
    command1 += f'-capability spvImageQuery '
    command1 += f'-capability spvImageGatherExtended '
    command1 += f'-capability spvSparseResidency '
    command1 += f'-capability spvMinLod '
    command1 += f'-capability spvFragmentFullyCoveredEXT '
    command1 += f'-capability spvGroupNonUniformBallot '
    # NV-DXVK: silence 41012 from gbuffer/integrate/rtxdi/restir/volume passes
    # (TraceRayInline → spvRayQueryKHR), particle_system_evolve.comp.slang and
    # any future WaveActiveAnyTrue use (spvGroupNonUniformVote), and the
    # WaveActiveSum/Min/Max calls in tonemapping_tone_curve / auto_exposure /
    # restir_gi_final_shading (spvGroupNonUniformArithmetic).
    command1 += f'-capability spvRayQueryKHR '
    # NV-DXVK [Perf.ShaderClock]: OpReadClockKHR. The capability is declared
    # unconditionally so slangc does not warn, but the shader only EMITS a clock
    # read when REMIX_SHADER_CLOCK_AVAILABLE is defined below - an unused
    # capability declaration is free, an emitted instruction on a driver without
    # the extension is a pipeline creation failure.
    command1 += f'-capability spvShaderClockKHR '

    # NV-DXVK [Perf.ShaderClock]: set to True to actually EMIT the clock reads.
    #
    # Left off for the first build on purpose. VK_KHR_shader_clock is Optional in
    # dxvk_extensions.h, so the device either advertises it or does not - and a
    # shader that emits OpReadClockKHR on a device without it fails PIPELINE
    # CREATION, which presents as a black screen rather than a missing log line.
    # So: build once with this False, confirm "VK_KHR_shader_clock" appears under
    # "Enabled device extensions" in remix-dxvk.log, then flip it and rebuild.
    # With it False every REMIX_CLOCK_* macro expands to nothing and the shaders
    # are bit-identical to before any of this landed.
    # CONFIRMED 2026-07-26: "VK_KHR_shader_clock" appears under "Enabled device
    # extensions" in remix-dxvk.log on this device (RTX 4080 Laptop, driver
    # 610.62.0). The claim at raytrace_args.h:326 that this build has no shader
    # clock support was about the extension never having been requested, not about
    # the hardware.
    REMIX_ENABLE_SHADER_CLOCK = True
    if REMIX_ENABLE_SHADER_CLOCK:
        command1 += f'-DREMIX_SHADER_CLOCK_AVAILABLE=1 '

    # NV-DXVK [Perf.CodeVolume]: code-volume switches. See
    # src/dxvk/shaders/rtx/utility/build_switches.h for the full rationale, the
    # measurements, and the refutation.
    #
    # BOTH DEFAULT TO True (everything compiled in). Setting them False was
    # tested on 2026-07-26 and the hypothesis it was built to test is REFUTED:
    # it took the gbuffer kernel from 826880 bytes / 255 registers to 350848 /
    # 168, and gb_primaryRays did not improve. Measured, all four corners:
    #
    #   switches   perfGbufferBlockThreads   gb_primaryRays
    #   ON         0                         24.085 ms
    #   ON         256                       23.788 ms   <- best, and functional
    #   OFF        256                       23.89  ms   <- code removal buys 0
    #   OFF        0                         28.8   ms   <- 20% CLIFF, see below
    #
    # The cliff is why False is a bad default to leave in the tree. At 128
    # threads the smaller shader lets a 3rd block become resident, and the
    # driver pays for those blocks with 33280 B of shared memory each - 100 KB
    # of the 128 KB L1/shared pool, leaving ~28 KB as data cache while 50% more
    # warps compete for it. perfGbufferBlockThreads=256 avoids it, but that is a
    # DIAGNOSTIC option guarded to the NRC+WBOIT+no-portals permutation, so any
    # permutation change silently drops back to 128 and eats the 20%.
    #
    # Set False only to re-test code volume on different hardware, and pair it
    # with perfGbufferBlockThreads=256 if you do. It costs the gbuffer debug
    # views (albedo, normals, geometry hash, gradients, PSR/POM), every rtx.perf*
    # ablation knob, and the shader clock - all for no measured gain.
    REMIX_ENABLE_GBUFFER_DEBUG_VIEWS = True
    REMIX_ENABLE_PERF_LADDERS = True
    command1 += f'-DREMIX_ENABLE_GBUFFER_DEBUG_VIEWS={1 if REMIX_ENABLE_GBUFFER_DEBUG_VIEWS else 0} '
    command1 += f'-DREMIX_ENABLE_PERF_LADDERS={1 if REMIX_ENABLE_PERF_LADDERS else 0} '

    command1 += f'-capability spvGroupNonUniformVote '
    command1 += f'-capability spvGroupNonUniformArithmetic '
    command1 += f'-capability SPV_KHR_non_semantic_info '
    command1 += f'-capability SPV_GOOGLE_user_type '

    # Force scalar block layout in shaders - buffers are required to be aligned as such by Neural Radiance Cache
    command1 += f'-fvk-use-scalar-layout '

    # NV-DXVK [Perf.DeviceLost]: source debug info, PER SHADER, opt-in.
    #
    # Aftermath can resolve a crashed shader's instruction offset to a source
    # line, but only if the SPIR-V carries debug info. Without it a dump
    # resolves to "gbuffer_psr_raygen @ 0x4b730" and stops there.
    #
    # This is NOT a global switch on purpose. Measured on
    # smooth_normals.comp.slang with this slangc (2025.10.4): 19,444 bytes ->
    # 115,216, i.e. 5.9x, and slang emits the same payload for -g1/-g2/-g3, so
    # there is no cheaper level to pick. The 216 built .spv total 145 MB today;
    # at 5.9x that is ~856 MB compiled into d3d11.dll, which is already 162 MB.
    # Whole-build debug info is not affordable here.
    #
    # Per shader it is free: the gbuffer PSR raygen is ~51 KB, so ~300 KB with
    # debug info. Add the variant names you are chasing, rebuild, and only
    # those grow. Names are variant names, matching the .spv filenames in
    # _Comp64Release/src/dxvk/rtx_shaders (not the .slang source name).
    #
    # NOTE this only pays off once a crash dump actually contains an "Active
    # Warps" section -- that is what carries the instruction offset to map. A
    # DMA page fault that resets the engine leaves no warps and no offset, and
    # then debug info changes nothing. Check with:
    #   py scripts-common/aftermath_decode.py --latest <game dir>
    SHADER_SOURCE_DEBUG_INFO = {
        # 'gbuffer_psr_raygen',
        # 'gbuffer_raygen',
    }

    if variantName in SHADER_SOURCE_DEBUG_INFO:
        command1 += f'-g2 '

    if generateSlangRepro:
      reproFile = os.path.join(args.output, variantName + ".slangRepro")
      command1 += f'-dump-repro {reproFile}'

    command1 += f'-o {destFile}'

    script_dir = os.path.dirname(os.path.realpath(__file__))

    postCommands = []

    if args.minify is not None:
        postCommands.append(f'{spirvOpt} {spirvOptFlags} {destFile} -o {destFile}')

    # NV-DXVK: post-process the .spv to inject StorageImage{Read,Write}
    # WithoutFormat capability declarations slangc fails to auto-emit.
    # See add_spirv_capabilities.py for details. Runs in-place; idempotent.
    # Last step to touch the .spv, so the header and the package both get the result.
    add_caps_script = os.path.join(script_dir, 'add_spirv_capabilities.py')
    postCommands.append(f'"{sys.executable}" "{add_caps_script}" {destFile}')

    # The preprocessed source stands for the files, so the result does not depend on any path.
    recipe = command1
    for path in [includePaths, f'-depfile {depFile}', f'-o {destFile}', inputFile, args.slangc]:
        recipe = recipe.replace(path, '')
    recipe += f'\n{args.minify} {spirvOptFlags if args.minify is not None else ""}'

    # Debug info names files and lines, which the preprocessed source does not have.
    hasDebugInfo = bool(slangDebugFlags) or variantName in SHADER_SOURCE_DEBUG_INFO or generateSlangRepro
    preprocessCommand = command1.replace(f'-depfile {depFile}', '').replace(f'-o {destFile}', '') + ' -E'
    task.seconds = shaderCache.seconds(variantName)
    task.commands = [createSlangStep(variantName, inputFile, command1, preprocessCommand, postCommands, recipe,
                                     destFile, depFile, bool(shaderCache.path) and not args.force and not hasDebugInfo)]

    # -binary switch just writes the SPV binary. With a package the headers are empty, see writeEmptyHeaders.
    if not args.binary and not args.package:
        # NOTE: rebuild shader if its generated header is missing
        task.outputs.append(headerFile)

        # Command to convert SPV into c array header
        shader_xxd = os.path.join(script_dir, 'shader_xxd.py')
        task.commands.append(f'"{sys.executable}" {shader_xxd} -i {destFile} -o {headerFile}')

    return task

# Read the shader variant specifications from the source code.
# The specifications must follow this pattern:
#    //!variant <name1> <defines...>
#    //!>       <defines-continued...>
# The defines can be all specified on the first line or split into multiple lines.
# Defines with values are supported, just use the NAME=VALUE syntax.
# After all variants are declared, a closing statement must be used:
#    //!end-variants
#
# The function returns a list of variantSpec items, where each item is [name, define1, define2...]
# An empty result means there was an error parsing the specifications.
#
# For example, if a shader my_shader.slang has these two variants:
#    //!variant my_shader_a.comp MY_CONST=0
#    //!variant my_shader_b.rgen MY_CONST=1
#    //!end-variants
# Then two outputs will be produced after the script finishes:
#    my_shader_a.comp -> my_shader_a.h with `const uint32_t my_shader_a[]`
#    my_shader_b.rgen -> my_shader_b.h with `const uint32_t my_shader_b[]`
#
# Matrix declarations are also supported for passes with cross-product variants.
# Use a matrix when a shader has independent feature dimensions and spelling out
# every `//!variant` line would be noisy or easy to desynchronize from C++.
#
# The matrix starts with `//!variant-matrix <base-name>`. The base name is the
# prefix used for generated shader names and for the companion
# `<base-name>_variants.h` header.
#
# `//!> common <defines...>` appends defines to every generated variant. Common
# lines are useful for shader-wide mode defines that should not affect naming.
#
# `//!> axis <axis-name> <suffix> <defines...>` declares one selectable value on
# an axis. Every axis value is combined with every value from the other axes.
# The axis name is used only for generated constants and X-macro parameters.
# The suffix contributes to the generated shader name, and may also override the
# shader stage by including a shader extension such as `.comp`, `.rgen`, or
# `.rchit`.
#
# A suffix of `-` means "no name suffix and no shader stage override". This is
# typically used for the default value of an axis, for example a feature-off
# value that should keep the shorter base shader name.
#
# `//!> order <axis-name...>` fixes the order used for generated names, X-macro
# parameters, and the emitted axis constants. If omitted, axes are emitted in
# declaration order.
#
# Matrix variants can still use `//!>` continuation lines. A continuation line
# extends the previous `common` or `axis` declaration with more defines.
#
# Each generated variant receives all common defines plus the defines from one
# value on each axis. If no axis suffix gives a shader extension, the input
# file extension is used as the shader stage.
#    //!variant-matrix my_shader
#    //!> common COMMON_DEFINE
#    //!> axis mode rayquery.comp USE_RAYQUERY
#    //!> axis mode raygen.rgen RAY_PIPELINE
#    //!> axis feature -
#    //!> axis feature debug ENABLE_DEBUG=1
#    //!> order mode feature
#    //!end-variants
# This expands to:
#    my_shader_rayquery.comp COMMON_DEFINE USE_RAYQUERY
#    my_shader_rayquery_debug.comp COMMON_DEFINE USE_RAYQUERY ENABLE_DEBUG=1
#    my_shader_raygen.rgen COMMON_DEFINE RAY_PIPELINE
#    my_shader_raygen_debug.rgen COMMON_DEFINE RAY_PIPELINE ENABLE_DEBUG=1
# It also emits my_shader_variants.h with axis constants and filtered X-macros
# for C++ selection code.
shaderTypeSuffixes = {
    ".comp", ".vert", ".geom", ".frag", ".rgen", ".rchit", ".rahit", ".rmiss", ".rint"
}

def getVariantMatrixToken(value):
    token = re.sub("[^a-zA-Z0-9]+", "_", value).strip("_")
    if len(token) == 0:
        token = "none"
    return token.upper()

def getVariantMatrixSuffixNameAndType(inputFile, lineno, suffix):
    if suffix == "-":
        return "", ""

    suffixName, suffixType = os.path.splitext(suffix)
    if suffixType != "" and suffixType not in shaderTypeSuffixes:
        print(f'{inputFile}:{lineno}: invalid shader type "{suffixType}" in variant matrix suffix "{suffix}"')
        return None, None

    return suffixName, suffixType

def writeVariantMatrixHeader(inputFile, matrix, axisOrder, variants):
    if args.binary:
        return

    baseToken = getVariantMatrixToken(matrix["base"])
    destFile = os.path.join(args.output, matrix["base"] + "_variants.h")
    lines = [
        "#pragma once",
        "",
        f"// Generated by compile_shaders.py from {os.path.basename(inputFile)}.",
        "",
    ]

    for axisName in axisOrder:
        axisToken = getVariantMatrixToken(axisName)
        for value in matrix["axes"][axisName]:
            valueToken = getVariantMatrixToken(value["label"])
            lines.append(f"#define RTX_SHADER_VARIANT_MATRIX_{baseToken}_{axisToken}_{valueToken} {value['index']}")
        lines.append("")

    for variant in variants:
        lines.append(f"#include <rtx_shaders/{variant['name']}.h>")
    lines.append("")

    variantTypes = sorted(set([variant["type"] for variant in variants]))

    for axisName in axisOrder:
        axisToken = getVariantMatrixToken(axisName)
        axisIndex = axisOrder.index(axisName)

        for value in matrix["axes"][axisName]:
            valueToken = getVariantMatrixToken(value["label"])
            for variantType in variantTypes:
                variantTypeToken = getVariantMatrixToken(variantType)
                matchingVariants = [
                    variant for variant in variants
                    if variant["axisValues"][axisIndex] == value["index"] and variant["type"] == variantType
                ]

                if len(matchingVariants) == 0:
                    continue

                macroName = f"RTX_SHADER_VARIANT_MATRIX_{baseToken}_{axisToken}_{valueToken}_{variantTypeToken}"
                lines.append(f"#define {macroName}(X) \\")

                for i, variant in enumerate(matchingVariants):
                    axisValues = ", ".join([str(axisValue) for axisValue in variant["axisValues"]])
                    line = f"  X({axisValues}, {variant['name']})"
                    if i != len(matchingVariants) - 1:
                        line += " \\"
                    lines.append(line)

                lines.append("")

    contents = "\n".join(lines)
    if os.path.exists(destFile):
        with open(destFile, "r") as file:
            if file.read() == contents:
                return

    with open(destFile, "w") as file:
        file.write(contents)

def expandVariantMatrix(inputFile, lineno, inputType, matrix):
    axes = matrix["axes"]
    axisOrder = matrix["order"] if matrix["order"] is not None else list(axes.keys())

    if len(axisOrder) == 0:
        print(f'{inputFile}:{lineno}: variant matrix has no axes')
        return []

    if len(axisOrder) != len(set(axisOrder)):
        print(f'{inputFile}:{lineno}: variant matrix order contains a duplicate axis')
        return []

    for axisName in axisOrder:
        if axisName not in axes:
            print(f'{inputFile}:{lineno}: variant matrix order references unknown axis "{axisName}"')
            return []

    for axisName in axes:
        if axisName not in axisOrder:
            print(f'{inputFile}:{lineno}: variant matrix axis "{axisName}" is not present in the order')
            return []

    combinations = [([], None, list(matrix["common"]), [])]

    for axisName in axisOrder:
        nextCombinations = []
        for value in axes[axisName]:
            suffixName, suffixType = getVariantMatrixSuffixNameAndType(inputFile, lineno, value["suffix"])

            if suffixName is None:
                return []

            for nameParts, variantType, variantDefines, axisValues in combinations:
                if suffixType != "" and variantType is not None and suffixType != variantType:
                    print(f'{inputFile}:{lineno}: variant matrix generated conflicting shader types "{variantType}" and "{suffixType}"')
                    return []

                nextNameParts = list(nameParts)
                if suffixName != "":
                    nextNameParts.append(suffixName)

                nextVariantType = suffixType if suffixType != "" else variantType
                nextCombinations.append((nextNameParts, nextVariantType, variantDefines + value["defines"], axisValues + [value["index"]]))

        combinations = nextCombinations

    result = []
    variants = []
    for nameParts, variantType, defines, axisValues in combinations:
        if variantType is None:
            if len(inputType) == 0:
                print(f'{inputFile}:{lineno}: shader type not specified in matrix axis or in the file name')
                return []
            variantType = inputType

        variantName = matrix["base"]
        if len(nameParts) != 0:
            variantName += "_" + "_".join(nameParts)

        variants.append({
            "name": variantName,
            "type": variantType,
            "axisValues": axisValues,
        })
        result.append([variantName + variantType] + defines)

    writeVariantMatrixHeader(inputFile, matrix, axisOrder, variants)

    return result

def parseShaderVariants(inputFile):
    result = []
    lineno = 0
    inputWithType = getShaderName(inputFile)
    inputName, inputType = os.path.splitext(inputWithType)
    endvariantsFound = False
    matrix = None
    with open(inputFile, "r") as file:
        for line in file:
            lineno += 1
            if line.startswith("//!variant-matrix"):
                if len(result) != 0 or matrix is not None:
                    print(f'{inputFile}:{lineno}: variant matrix must be the first variant declaration')
                    return []

                parts = line.split()
                if len(parts) != 2:
                    print(f'{inputFile}:{lineno}: invalid shader variant matrix specification')
                    return []

                matrix = {
                    "base": parts[1],
                    "common": [],
                    "axes": {},
                    "order": None,
                }

            elif line.startswith("//!variant"):
                if matrix is not None:
                    print(f'{inputFile}:{lineno}: explicit variants cannot be mixed with a variant matrix')
                    return []

                parts = line.split()
                if len(parts) < 2:
                    print(f'{inputFile}:{lineno}: invalid shader variant specification')
                    return []

                # Parse the variant name and see if it has a shader type override
                variantName, variantType = os.path.splitext(parts[1])
                if len(variantType) != 0:
                    variantWithType = parts[1]
                else:
                    if len(inputType) == 0:
                        print(f'{inputFile}:{lineno}: shader type not specified here or in the file name')
                        return []
                    variantWithType = variantName + inputType

                # Concatenate the variant name back with the defines
                result.append([variantWithType] + parts[2:])

            elif line.startswith("//!>"):
                parts = line.split()
                if matrix is not None:
                    if len(parts) < 2:
                        continue

                    command = parts[1]
                    if command == "common":
                        matrix["common"] += parts[2:]
                    elif command == "axis":
                        if len(parts) < 4:
                            print(f'{inputFile}:{lineno}: invalid variant matrix axis declaration')
                            return []

                        axisName = parts[2]
                        suffix = parts[3]
                        if axisName not in matrix["axes"]:
                            matrix["axes"][axisName] = []

                        suffixName, _ = getVariantMatrixSuffixNameAndType(inputFile, lineno, suffix)
                        if suffixName is None:
                            return []

                        label = "none" if suffix == "-" else suffixName
                        matrix["axes"][axisName].append({
                            "suffix": suffix,
                            "defines": parts[4:],
                            "label": label,
                            "index": len(matrix["axes"][axisName]),
                        })
                    elif command == "order":
                        matrix["order"] = parts[2:]
                    else:
                        print(f'{inputFile}:{lineno}: unknown variant matrix command "{command}"')
                        return []

                    continue

                if len(result) == 0:
                    print(f'{inputFile}:{lineno}: variant continuation must follow a declaration')
                    return []

                if len(parts) > 1:
                    # Append the declarations found on this line to the previous variant
                    result[-1] += parts[1:]

            elif line.startswith("//!end-variants"):
                endvariantsFound = True
                if matrix is not None:
                    result = expandVariantMatrix(inputFile, lineno, inputType, matrix)
                break

            elif (line.startswith("//!") or line.startswith("//>")) and len(result) != 0:
                print(f'{inputFile}:{lineno}: warning: this looks like a variant declaration but is not one')

    if matrix is not None:
        if not endvariantsFound:
            print(f'{inputFile}:{lineno}: no !end-variants found in the file')
        return result
    elif len(result) == 0:
        result = [[inputWithType]]
    elif not endvariantsFound:
        # If there are any !variant declarations, there must be an !endvariants statement somewhere
        print(f'{inputFile}:{lineno}: no !end-variants found in the file')
        return []
    return result

# Headers that are already empty are left alone, so nothing that includes them recompiles.
def writeEmptyHeaders(shaderNames):
    for name in shaderNames:
        headerFile = os.path.join(args.output, name + '.h')
        if not os.path.exists(headerFile) or os.path.getsize(headerFile) != 0:
            open(headerFile, 'w').close()

tasks = []
shaderNames = []

if onlyShaders is not None:
    # Names the source of a live reload in the log, see live_shader.py.
    import live_shader
    print(f'[ShaderSource] {live_shader.source_stamp(args.input)}', flush = True)

for root, dirs, files in os.walk(args.input):
    for name in files:
        task = None
        inputFile = os.path.join(root, name)
        if name.endswith(".comp") \
        or name.endswith(".vert") \
        or name.endswith(".geom") \
        or name.endswith(".frag") \
        or name.endswith(".rgen") \
        or name.endswith(".rchit") \
        or name.endswith(".rahit") \
        or name.endswith(".rmiss") \
        or name.endswith(".rint"):
            shaderNames.append(getShaderName(inputFile))
            if args.headersonly:
                continue
            task = createGlslangTask(inputFile)
            if task.needsBuild():
                tasks.append(task)

        elif name.endswith(".slang"):
            variants = parseShaderVariants(inputFile)

            if len(variants) == 0:
                # Couldn't parse the variant specifications, exit with an error code
                sys.exit(2)

            # Create tasks for each variant
            for variantSpec in variants:
                shaderNames.append(os.path.splitext(variantSpec[0])[0])
                if args.headersonly:
                    continue
                task = createSlangTask(inputFile, variantSpec)
                if task.needsBuild():
                    tasks.append(task)

if emptyHeaders:
    writeEmptyHeaders(shaderNames)

if args.headersonly:
    # Left untouched when it exists, so that the C++ waiting for it is not seen as out of date.
    if not os.path.exists(args.headersonly):
        open(args.headersonly, 'w').close()
    sys.exit(0)

if onlyShaders is not None:
    staleCount = len(tasks)
    tasks = [task for task in tasks
             if os.path.splitext(os.path.basename(task.outputs[0]))[0].lower() in onlyShaders]
    print(f'Compiling {len(tasks)} of {staleCount} out of date shaders, the rest are not in use')

elif args.package and usedShaders and os.environ.get('REMIX_ALL_SHADERS', '0') in ('', '0'):
    shaderOf = lambda task: os.path.splitext(os.path.basename(task.outputs[0]))[0].lower()
    skipped = [task for task in tasks if shaderOf(task) not in usedShaders]
    tasks = [task for task in tasks if shaderOf(task) in usedShaders]
    # An outdated shader must not stay in the package, where the game would take it for a current one.
    removed = [task.outputs[0] for task in skipped if os.path.exists(task.outputs[0])]
    for path in removed + ([args.package, args.package + '.pkg'] if removed else []):
        if os.path.exists(path):
            os.remove(path)
    print(f'Compiling {len(tasks)} out of date shaders. Skipped {len(skipped)} that no game has loaded (REMIX_ALL_SHADERS=1 builds them)')

if len(tasks):
    threads = []
    tasks.sort(key = lambda task: -task.seconds)
    # spirv-opt and the script below change the result, so they are part of what compiles it.
    toolDir = os.path.dirname(args.slangc)
    compilerHash = shader_cache.hash_files(
        [args.slangc] + [os.path.join(toolDir, x) for x in ['slang.dll', 'slang-glslang.dll', 'slang-glsl-module.dll']] +
        [spirvOpt + ('.exe' if os.name == 'nt' else ''), spirvOptConfig,
         os.path.join(os.path.dirname(os.path.abspath(__file__)), 'add_spirv_capabilities.py')])
    # Memory is what limits this on most machines, and memoryPool looks after that: slangc crashes
    # (0xC0000005 / 0xC0000409) with no output when it runs out.
    threadCount = (
        min(int(os.environ.get('SLANG_MAX_JOBS', '16')), multiprocessing.cpu_count())
        if args.parallel else 1
    )
    for i in range(threadCount):
        thread = threading.Thread(target = runTasks, args = (tasks,))
        thread.start()
        threads.append(thread)
        
    for thread in threads:
        thread.join()
    shaderCache.close()

if terminate:
    sys.exit(1)

def packShaders(packagePath, listFile, spvFiles, packager):
    def packShadersStep():
        os.makedirs(os.path.dirname(packagePath), exist_ok = True)
        with open(listFile, 'w') as file:
            file.write('\n'.join(spvFiles) + '\n')

        command = [packager, '-l', listFile, '-o', packagePath, '-b', os.path.abspath(args.output), '-c', '0']
        process = subprocess.run(command, stdout = subprocess.PIPE, stderr = subprocess.PIPE)
        output = (process.stdout + process.stderr).decode('utf-8', errors = 'replace').strip()
        if process.returncode == 0:
            os.remove(listFile)
        return (process.returncode, output)
    return packShadersStep

# The header is left untouched when its contents would not change, so that a rebuild which produces an identical package
# does not force the sources including it to recompile.
def writePackageHeader(name, size, crc32):
    content = '#pragma once\n\n#include <cstdint>\n\n' \
        f'static constexpr const char* kShaderPackageName = "{name}";\n' \
        f'static constexpr uint32_t kShaderPackageSize = {size};\n' \
        f'static constexpr uint32_t kShaderPackageCrc32 = {crc32};\n'
    if os.path.exists(packageHeaderPath):
        with open(packageHeaderPath, 'r') as file:
            if file.read() == content:
                return
    os.makedirs(os.path.dirname(packageHeaderPath), exist_ok = True)
    with open(packageHeaderPath, 'w') as file:
        file.write(content)

def compressShaderPackage(packagePath, compressedPath):
    def compressShadersStep():
        # The tool itself takes minutes on one thread, the library next to it does the same on all of them.
        try:
            compress_shader_package.compress(packagePath, compressedPath,
                                             os.path.join(os.path.dirname(args.blobcompress), 'liblzma.dll'))
        except (OSError, RuntimeError) as error:
            return (1, str(error))
        return (0, '')
    return compressShadersStep

# Writes the header with the uncompressed package size and the CRC32 of the final package file.
def writePackageHeaderStep(packagePath, uncompressedPath):
    def writeHeaderStep():
        crc32 = 0
        with open(packagePath, 'rb') as file:
            while True:
                chunk = file.read(1 << 20)
                if not chunk:
                    break
                crc32 = zlib.crc32(chunk, crc32)
        size = os.path.getsize(uncompressedPath)
        writePackageHeader(os.path.basename(packagePath), size, f'0x{crc32 & 0xffffffff:08x}')
        return (0, '')
    return writeHeaderStep

# Creates the tasks that turn the compiled .spv shaders into the final package.
# The returned list is ordered by dependency: .spv files -> uncompressed package -> optional compressed package -> header.
def createPackageTasks(packagePath):
    scriptDir = os.path.dirname(os.path.realpath(__file__))
    packager = os.path.normpath(os.path.join(scriptDir, '..', 'external', 'rtxio', 'bin', 'x64', 'RtxIoResourcePackager.exe'))
    if not os.path.exists(packager):
        print(f'RTX IO packager not found: {packager}')
        return None

    outputDir = os.path.abspath(args.output)
    spvFiles = sorted(os.path.join(outputDir, x) for x in os.listdir(outputDir) if x.endswith('.spv'))
    if len(spvFiles) == 0:
        print(f'No .spv shaders found in {outputDir} to package.')
        return None

    finalPath = os.path.abspath(packagePath)

    # Compression is optional and is skipped when shader_blob_compress is not available.
    compress = bool(args.blobcompress) and os.path.exists(args.blobcompress)
    if args.blobcompress and not compress:
        print(f'shader_blob_compress not found: {args.blobcompress}, skipping package compression.')

    # Without compression the packager writes straight to the final path,
    # which is equivalent to renaming the intermediate package to packagePath.
    pkgPath = finalPath + '.pkg' if compress else finalPath

    # The artifacts are not interchangeable between compression modes, so switching discards them.
    modePath = finalPath + '.mode'
    mode = 'compressed' if compress else 'uncompressed'
    previousMode = None
    if os.path.exists(modePath):
        with open(modePath, 'r') as file:
            previousMode = file.read().strip()
    if previousMode != mode:
        for stale in [finalPath, finalPath + '.pkg', packageHeaderPath]:
            if os.path.exists(stale):
                os.remove(stale)
        os.makedirs(os.path.dirname(finalPath), exist_ok = True)
        with open(modePath, 'w') as file:
            file.write(mode + '\n')

    packTask = Task()
    packTask.customName = f'{os.path.basename(pkgPath)} ({len(spvFiles)} shaders)'
    packTask.inputs = spvFiles + [packager]
    packTask.outputs = [pkgPath]
    packTask.commands = [packShaders(pkgPath, pkgPath + '.list.txt', spvFiles, packager)]
    tasks = [packTask]

    if compress:
        compressTask = Task()
        compressTask.customName = os.path.basename(finalPath)
        compressTask.inputs = [pkgPath, args.blobcompress]
        compressTask.outputs = [finalPath]
        compressTask.commands = [compressShaderPackage(pkgPath, finalPath)]
        tasks.append(compressTask)

    headerTask = Task()
    headerTask.customName = os.path.basename(packageHeaderPath)
    headerTask.inputs = [finalPath, pkgPath]
    headerTask.outputs = [packageHeaderPath]
    headerTask.commands = [writePackageHeaderStep(finalPath, pkgPath)]
    tasks.append(headerTask)

    return tasks

if args.package:
    packageTasks = createPackageTasks(args.package)
    if packageTasks is None:
        sys.exit(1)

    runTasks(packageTasks)

    if terminate:
        sys.exit(1)
