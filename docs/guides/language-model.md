# Let a language model do it

**At the end:** a model, such as Claude, makes a picture for you and shows it.

![A street seen at a slant in evening sun: parked cars in bays and a row of houses with pitched roofs, porches and paths](../images/car-park-street.webp)

*The car park recipe's `roadside` layout, simulated: 7 cm pixels ([credits](../images/CREDITS.md)).*

ORSS has an **[MCP](../learn/glossary.md#mcp) server**. MCP (Model Context Protocol) is how a language model (an LLM) uses a program on your computer. Once connected, type a sentence like this:

> Make a project called first-picture with a car park of 20 bays, take a quick picture of it as a drone would, and show me the picture.

## Set up once

[Install ORSS](install.md). Then, in the folder of ORSS, fetch the data that scenes use (22 MB; it asks first):

```bash
source .venv/bin/activate
orss data get
```

On Windows the first line is `.venv\Scripts\activate`.

Then connect your program. It needs the **full path** of the `orss` command, which `which orss` prints (on Windows: `where orss`), and a folder of its own for projects. The server can read and write only there.

**Claude Code.** Put your two paths in this command:

```bash
claude mcp add orss -- /path/to/ORSS/.venv/bin/orss mcp --workspace /path/to/projects --create
```

**Claude Desktop.** Open Settings, Developer, Edit Config. Add this to `claude_desktop_config.json` and restart the program:

```json
{
  "mcpServers": {
    "orss": {
      "command": "/path/to/ORSS/.venv/bin/orss",
      "args": ["mcp", "--workspace", "/path/to/projects", "--create"]
    }
  }
}
```

Another program that speaks MCP takes the same command and arguments. More ways are in [The MCP server](mcp.md#running-it).

## What the model does

Your program asks you to allow each new tool. For the sentence above, the model:

1. reads the server's guide, and creates a project;
2. writes the car park scene and a sensor (the camera);
3. asks you about 3D models. It says how large the download is, and fetches them when you agree;
4. saves a **run**, checks it and starts it;
5. waits, then shows the picture and reads you the warnings.

A quick picture takes under a minute once the models are there. Ask for a "full" one for full size, which takes much longer.

## Go on

Try these:

- "Make the sun low in the evening and take it again."
- "Show me a plan of the scene before you run it."
- "Why does the grass look brighter than the asphalt in the near infrared?"
- "What is the NDVI of the grass?" The model reads the numbers from the image; no file is needed.

The project is ordinary files in your projects folder. To look at it in the Studio, run `orss studio --workspace /path/to/projects`.

A model can be wrong. Read the warnings it shows you: results are not yet checked against field measurements.

**Next:** [Get data](data.md)
