from pathlib import Path
import subprocess
import sys


project_folder = Path(__file__).resolve().parent

# Existing Python 3.12 installation on your computer.
python_312 = Path(
    r"C:\Users\Pratik\.cache\codex-runtimes"
    r"\codex-primary-runtime\dependencies\python\python.exe"
)

environment_folder = project_folder / ".venv"
environment_python = environment_folder / "Scripts" / "python.exe"
simulation_script = project_folder / "src" / "core" / "learn_sofa.py"
requirements_file = project_folder / "requirements.txt"


def run_command(arguments):
    subprocess.run(
        [str(argument) for argument in arguments],
        cwd=project_folder,
        check=True,
    )


def main():
    if not simulation_script.is_file():
        raise FileNotFoundError(
            f"Expected learn_sofa.py at:\n{simulation_script}"
        )

    # Create the environment if it does not already exist.
    if not environment_python.is_file():
        if not python_312.is_file():
            raise FileNotFoundError(
                f"Python 3.12 was not found:\n{python_312}"
            )

        print("Creating the Python 3.12 environment...", flush=True)

        run_command([
            python_312,
            "-m",
            "venv",
            environment_folder,
        ])

    # Verify an existing environment also uses Python 3.12, 64-bit.
    run_command([
        environment_python,
        "-c",
        (
            "import sys; "
            "assert sys.version_info[:2] == (3, 12), "
            "'This .venv uses a different Python version. "
            "Rename it and run setup again.'; "
            "assert sys.maxsize > 2**32, "
            "'SOFA requires 64-bit Python.'; "
            "print('Environment Python:', sys.version)"
        ),
    ])

    print("\nInstalling Python packages...", flush=True)

    run_command([
        environment_python,
        "-m",
        "pip",
        "install",
        "--upgrade",
        "pip",
    ])

    # Reuse saved versions on subsequent runs.
    if requirements_file.is_file():
        run_command([
            environment_python,
            "-m",
            "pip",
            "install",
            "-r",
            requirements_file,
        ])
    else:
        run_command([
            environment_python,
            "-m",
            "pip",
            "install",
            "numpy",
            "scipy",
            "pybind11==2.12.0",
            "matplotlib",
            "h5py",
        ])

        installed_packages = subprocess.check_output(
            [str(environment_python), "-m", "pip", "freeze"],
            cwd=project_folder,
            text=True,
        )

        requirements_file.write_text(
            installed_packages,
            encoding="utf-8",
        )

    print("\nRunning learn_sofa.py...", flush=True)

    run_command([
        environment_python,
        simulation_script,
    ])

    print("\nSelect this interpreter in your editor:")
    print(environment_python)


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as error:
        print(f"\nSetup or simulation failed:\n{error}", file=sys.stderr)
        sys.exit(1)