# Topic template

Copy the front matter into a file under `content/`. Replace every placeholder with supplied text. Leave the body empty for pending material. If no description has been provided, omit the file. The outline entry still appears.

```yaml
---
id: "<exact manifest ID>"
title: "<exact outline title>"
description: "<supplied summary>"
status: pending
---
```

For an authored page, change the status to `draft`, add supplied metadata from the [schema](content-schema.md) and choose the relevant sections below. Remove empty sections and instructions. Use the supplied ordering and symbols. The page adds the title, connection links and bibliography from metadata.

```mdx
## Introduction

## Problem and motivation

## Learning objectives

## Prerequisites

## Intuition

## Notation

## Mathematical formulation

## Derivation

## Geometric interpretation

## Algorithm

### Pseudocode

## Worked numerical example

## Implementation

### NumPy

### scikit-learn

### Results

### From the equation to the code

## Computational complexity

## Assumptions

## Advantages and limitations

## Failure cases and common mistakes

## Comparison with related methods

## Applications

## Exercises

## Mini-project

## Revision summary
```

Use the [math guide](mathematical-notation.md) for inline math, displays, named equations and references. Choose frameworks to match the model. See [implementation examples](content-authoring.md#model-implementation-examples) for Colab-ready snippets. Use `prerequisites`, `related`, `relationships` and `references` only with supplied targets and sources. The renderer appends references when no bibliography block is present.

## Add a module

Add the exact supplied category or parent and its numbered children to the outline. Preserve prior numbering and nesting. Ingest, inspect the manifest diff, then add individual MDX files as material arrives. Category cards and the sidebar derive from the outline. A new category gets a fallback diagram and icon if no custom artwork is supplied.

To extend an existing roadmap level, edit its Markdown under `content/roadmap.md`. Add only documented reading IDs to the matching level in `components/Roadmap.tsx`. Level numbers are persistent anchors and storage keys. A change to the 17-level structure needs a coordinated update to the guide parser, reading map, paths and tests. Verify with the release commands in the [README](../README.md#verify-a-release).
