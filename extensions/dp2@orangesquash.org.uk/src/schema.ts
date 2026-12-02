// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

/** The kind of value that a decoder expected. */
export type Expected =
  | { kind: "string" | "int" | "float" | "bool" | "array" | "map" }
  | { kind: "object"; name: string | null }
  | { kind: "enum"; name: string | null; values: readonly string[] };

/**
 * The daemon's reply does not match the interface description. `path` gives
 * the location of the unexpected value, for example
 * `GetStatus.status.active_effect.id`.
 */
export class ReplyShapeError extends Error {
  readonly path: string;
  readonly expected: Expected;

  constructor(path: string, expected: Expected) {
    super(`dp2 sent an unexpected value at ${path}`);
    this.path = path;
    this.expected = expected;
  }
}

/** Decodes one wire value and checks that it has the expected type. */
export interface Schema<T> {
  decode(value: unknown, path: string): T;
}

function scalar<T>(
  kind: "string" | "int" | "float" | "bool",
  accepts: (value: unknown) => value is T,
): Schema<T> {
  return {
    decode(value, path) {
      if (!accepts(value)) {
        throw new ReplyShapeError(path, { kind });
      }
      return value;
    },
  };
}

export const string = scalar(
  "string",
  (value): value is string => typeof value === "string",
);
export const int = scalar("int", (value): value is number =>
  Number.isInteger(value),
);
export const float = scalar(
  "float",
  (value): value is number => typeof value === "number",
);
export const bool = scalar(
  "bool",
  (value): value is boolean => typeof value === "boolean",
);

/**
 * Accepts a value of `inner`, null, or an absent field. The daemon leaves out
 * null fields, so an absent field and null both decode to `null`.
 */
export function optional<T>(inner: Schema<T>): Schema<T | null> {
  return {
    decode(value, path) {
      return value === undefined || value === null
        ? null
        : inner.decode(value, path);
    },
  };
}

/**
 * A list. An item with an enum value that this build does not know is left
 * out of the result. The Shell keeps the extension loaded across a daemon
 * upgrade, so a newer daemon can send a kind of job or effect that this build
 * predates, and the rest of the list is still usable.
 */
export function array<T>(inner: Schema<T>): Schema<T[]> {
  return {
    decode(value, path) {
      if (!Array.isArray(value)) {
        throw new ReplyShapeError(path, { kind: "array" });
      }
      return value.flatMap((item, index) => {
        try {
          return [inner.decode(item, `${path}[${index}]`)];
        } catch (err) {
          if (err instanceof ReplyShapeError && err.expected.kind === "enum") {
            return [];
          }
          throw err;
        }
      });
    },
  };
}

function isObject(value: unknown): value is object {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function map<T>(inner: Schema<T>): Schema<Record<string, T>> {
  return {
    decode(value, path) {
      if (!isObject(value)) {
        throw new ReplyShapeError(path, { kind: "map" });
      }
      return Object.fromEntries(
        Object.entries(value).map(([key, item]) => [
          key,
          inner.decode(item, `${path}.${key}`),
        ]),
      );
    },
  };
}

/**
 * Returns the fields of the object at `path`, for a struct's decoder. `name`
 * is the IDL struct's name, or null for an anonymous struct.
 */
export function fieldsOf(
  value: unknown,
  path: string,
  name: string | null,
): Map<string, unknown> {
  if (!isObject(value)) {
    throw new ReplyShapeError(path, { kind: "object", name });
  }
  return new Map(Object.entries(value));
}

/**
 * An IDL enum named `name`, or an anonymous enum when `name` is null. Its
 * values are strings on the wire.
 */
export function enumeration<const V extends readonly string[]>(
  name: string | null,
  values: V,
): Schema<V[number]> {
  const accepts = (value: unknown): value is V[number] =>
    values.some((candidate) => candidate === value);
  return {
    decode(value, path) {
      if (!accepts(value)) {
        throw new ReplyShapeError(path, { kind: "enum", name, values });
      }
      return value;
    },
  };
}

declare const brand: unique symbol;

/**
 * A `T` with a type-level brand. Only the brand's decoder creates branded
 * values, so a plain string cannot be passed where an id is expected.
 */
export type Branded<T, B extends string> = T & { readonly [brand]: B };

// The brand exists only in the type system, so these guards are where a
// decoded value becomes a branded one.
function isBrandedString<B extends string>(
  value: unknown,
): value is Branded<string, B> {
  return typeof value === "string";
}

function isBrandedInt<B extends string>(
  value: unknown,
): value is Branded<number, B> {
  return Number.isInteger(value);
}

/** Decodes a string and gives it the brand `B`. */
export function brandedString<B extends string>(): Schema<Branded<string, B>> {
  return {
    decode(value, path) {
      if (!isBrandedString<B>(value)) {
        throw new ReplyShapeError(path, { kind: "string" });
      }
      return value;
    },
  };
}

/** Decodes an integer and gives it the brand `B`. */
export function brandedInt<B extends string>(): Schema<Branded<number, B>> {
  return {
    decode(value, path) {
      if (!isBrandedInt<B>(value)) {
        throw new ReplyShapeError(path, { kind: "int" });
      }
      return value;
    },
  };
}
