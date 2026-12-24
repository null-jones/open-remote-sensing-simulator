# Install ORSS

**At the end:** ORSS is open in your web browser.

There is no download yet, so you build ORSS from its source code. You type a few commands. Then you work in the browser.

You need a computer with macOS, Linux or Windows, an internet connection and about 3 GB of free disk space. It is developed on macOS and tested on Ubuntu Linux. On Windows the automatic tests pass, but no person has tried these steps there.

## Open a terminal

A **terminal** is a window where you type a command and press Enter to run it. Copy each grey block below into it, one line at a time, and wait until a line has finished before you paste the next.

| System | How to open it |
|---|---|
| macOS | press Command and Space, type `Terminal`, press Enter |
| Ubuntu Linux | press Ctrl, Alt and T |
| Windows | open the Start menu, type `PowerShell`, press Enter |

## 1. Install git and mise

**git** fetches the source code. **mise** installs the other programs that ORSS needs, at the right versions.

**macOS.** The first line opens a window: press **Install** and wait until it is done. If it says the tools are already installed, go on.

```bash
xcode-select --install
curl -fsSL https://mise.run/zsh | sh
```

**Ubuntu Linux.** `sudo` asks for your password. Nothing appears while you type it.

```bash
sudo apt-get update
sudo apt-get install -y git curl
curl -fsSL https://mise.run/bash | sh
```

**Windows.**

```powershell
winget install --id Git.Git -e --source winget
winget install jdx.mise
```

Now **close the terminal and open a new one**, so that it finds the new programs. Check them:

```bash
git --version
mise --version
```

Each prints a version number. If `mise` is "not found", follow [mise's own steps](https://mise.jdx.dev/getting-started.html).

## 2. Get ORSS and build it

```bash
git clone https://github.com/null-jones/open-remote-sensing-simulator.git
cd open-remote-sensing-simulator
mise trust
mise run setup
mise run studio-setup
mise run studio-build
```

| Command | What it does |
|---|---|
| `git clone` | copies the source code into a new folder |
| `cd` | goes into that folder |
| `mise trust` | lets mise use the settings file in this folder |
| `mise run setup` | installs Python and the packages ORSS needs |
| `mise run studio-setup` | fetches the parts of the browser interface |
| `mise run studio-build` | builds the browser interface |

After `cd`, mise may complain that the folder is not trusted. The next line fixes that.

This downloads several hundred megabytes and can take several minutes. A line that says `orss-core not built` is fine: ORSS then uses a slower part written in Python. Warnings about large "chunks" at the end are also fine.

## 3. Start ORSS

```bash
mise exec -- uv run orss studio
```

Your browser opens with the **Studio**, the part of ORSS you work in. You see **No projects yet**. If no browser opens, copy the address that the terminal prints into one.

The terminal also prints one line that starts with `Data not here yet:`. It is normal: you have not fetched the data yet. The first picture does that with one button.

**Leave the terminal open** while you use ORSS. To stop, press Ctrl and C in the terminal, or press the ⓘ button at the top right and then **Quit ORSS**.

## Start it again another day

Open a terminal and type:

```bash
cd open-remote-sensing-simulator
mise exec -- uv run orss studio
```

To get a newer ORSS, type `git pull` in that folder, then the last three lines of step 2.

**Next:** [Your first image](getting-started.md)
