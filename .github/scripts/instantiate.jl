# Provision the disposable CI checkout using the fork sources declared by the
# package, including on Julia 1.10, which does not read [sources] itself.
using Pkg
using TOML

root = normpath(joinpath(@__DIR__, "..", ".."))
environment = isempty(ARGS) ? root : abspath(only(ARGS))
project_file = joinpath(root, "Project.toml")
project = TOML.parsefile(project_file)
specs = Pkg.PackageSpec[]
for (name, source) in get(project, "sources", Dict())
    path = if haskey(source, "path")
        normpath(joinpath(root, source["path"]))
    else
        # Keep the clone for the following build/test steps in this CI job.
        parent = mktempdir(get(ENV, "RUNNER_TEMP", tempdir()); cleanup=false)
        destination = joinpath(parent, name)
        run(`git clone --depth=1 --branch $(source["rev"]) $(source["url"]) $destination`)
        destination
    end
    # A url source and a path develop conflict on newer Pkg versions. The
    # checkout is disposable; all subsequent steps use this same local clone.
    project["sources"][name] = Dict("path" => path)
    push!(specs, Pkg.PackageSpec(; name, path))
end
open(project_file, "w") do io
    TOML.print(io, project)
end

Pkg.activate(environment)
environment == root || push!(specs, Pkg.PackageSpec(; path=root))
isempty(specs) || Pkg.develop(specs)
Pkg.instantiate()
