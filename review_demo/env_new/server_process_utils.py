import ctypes
import os
import signal

from repo_paths import resolve_processing_java, resolve_server_saved_path, resolve_server_sketch_dir


_PR_SET_PDEATHSIG = 1


def _set_parent_death_signal():
    """Ask the kernel to terminate the launcher if the Python parent dies."""
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        if libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM) != 0:
            return

        # If the parent died before prctl() ran, avoid leaving the child behind.
        if os.getppid() == 1:
            os.kill(os.getpid(), signal.SIGTERM)
    except Exception:
        pass


def build_server_launch_command(base_command):
    """
    Wrap the simulation launcher so parent death or shell exit tears down
    the whole server process group instead of leaving xvfb/java children alive.
    """
    return (
        "trap 'trap - EXIT HUP INT TERM; kill -TERM 0' EXIT HUP INT TERM; "
        f"{base_command} & "
        "wait $!"
    )


def build_server_popen_kwargs():
    return {
        "shell": True,
        "start_new_session": True,
        "preexec_fn": _set_parent_death_signal,
    }


def build_processing_server_command(server_sketch_dir, port, flow_flag, reynolds_number, u_inf):
    processing_java = resolve_processing_java()
    sketch_dir = resolve_server_sketch_dir(server_sketch_dir)
    return (
        f'xvfb-run -a "{processing_java}" '
        f'--sketch="{sketch_dir}" --run '
        f"{port} {flow_flag} {reynolds_number} {u_inf}"
    )


def get_server_saved_layout_path(server_sketch_dir, layout_dir, file_name, required=True):
    return resolve_server_saved_path(
        server_sketch_dir,
        layout_dir,
        file_name,
        required=required,
    )
