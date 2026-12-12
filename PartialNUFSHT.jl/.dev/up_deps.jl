# A simple script for updating the manifest in all environments.

using Pkg: Pkg
using REPL: REPL

function update_deps(root = pwd(); pkg = nothing, precompile::Bool = false, auto_all::Bool = false)
    root = abspath(root)
    projects = String[]

    for (dir, _, _) in walkdir(root)
        project = Pkg.Types.projectfile_path(dir; strict = true)
        isnothing(project) || push!(projects, project)
    end

    isempty(projects) && return nothing

    if !auto_all
        menu = REPL.TerminalMenus.MultiSelectMenu(relpath.(projects, root); charset = :ascii)
        selected = REPL.TerminalMenus.request("Select environments to update:", menu)
        projects = projects[sort!(collect(selected))]
        isempty(projects) && return nothing
    end

    main_project = Pkg.Types.projectfile_path(root; strict = true)

    if !auto_all
        candidates = isnothing(main_project) ? projects : unique([main_project; projects])

        menu = REPL.TerminalMenus.RadioMenu(relpath.(candidates, root); charset = :ascii)
        selected = REPL.TerminalMenus.request("Select the main package to develop:", menu)
        selected < 1 && return nothing
        main_project = candidates[selected]
    end

    main_uuid = isnothing(main_project) ? nothing : Pkg.Types.read_project(main_project).uuid

    precompile_setting = precompile ? get(ENV, "JULIA_PKG_PRECOMPILE_AUTO", nothing) : "0"

    withenv("JULIA_PKG_PRECOMPILE_AUTO" => precompile_setting) do

        # Develop the local package in environments that depend on it.
        if !isnothing(main_uuid)
            for project in projects
                project == main_project && continue
                main_uuid in values(Pkg.Types.read_project(project).deps) ||
                    continue

                @static if VERSION >= v"1.13"
                    Pkg.Types.find_root_base_project(project) ==
                        Pkg.Types.find_root_base_project(main_project) &&
                        continue
                end

                Pkg.activate(project) do
                    Pkg.develop(; path = relpath(dirname(main_project)))
                end
            end
        end

        # Update each workspace or independent environment.
        @static if VERSION >= v"1.12"
            if isnothing(pkg)
                projects = unique(Pkg.Types.find_root_base_project.(projects))
            end
        end

        for project in projects
            @info "Updating environment" project

            Pkg.activate(project) do
                if !isnothing(pkg)
                    Pkg.update(pkg)
                else
                    @static if VERSION >= v"1.12"
                        Pkg.update(; workspace = true)
                    else
                        Pkg.update()
                    end
                end
            end
        end
    end

    return nothing
end

root = dirname(@__DIR__)
update_deps(root; auto_all = true)
