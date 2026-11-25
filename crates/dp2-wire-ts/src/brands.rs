// SPDX-FileCopyrightText: 2026 Iain Lane <iain@orangesquash.org.uk>
//
// SPDX-License-Identifier: GPL-3.0-or-later

/// A TypeScript brand on a string or integer field, so the extension cannot
/// pass one kind of identifier where another is expected. The IDL has no
/// identifier types, so the brands come from [`brand`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Brand {
    EffectId,
    JobId,
    ModelId,
    SourceName,
}

impl Brand {
    /// The TypeScript type of the branded values.
    pub(crate) const fn type_name(self) -> &'static str {
        match self {
            Self::EffectId => "EffectId",
            Self::JobId => "JobId",
            Self::ModelId => "ModelId",
            Self::SourceName => "SourceName",
        }
    }

    /// The name of the schema constant that decodes the branded values.
    pub(crate) const fn schema(self) -> &'static str {
        match self {
            Self::EffectId => "effectId",
            Self::JobId => "jobId",
            Self::ModelId => "modelId",
            Self::SourceName => "sourceName",
        }
    }

    /// The TypeScript type of the values before they are branded.
    pub(crate) const fn base_type(self) -> &'static str {
        match self {
            Self::JobId => "number",
            Self::EffectId | Self::ModelId | Self::SourceName => "string",
        }
    }

    /// The `schema.ts` function that makes the brand's decoder.
    pub(crate) const fn constructor(self) -> &'static str {
        match self {
            Self::JobId => "brandedInt",
            Self::EffectId | Self::ModelId | Self::SourceName => "brandedString",
        }
    }
}

/// Returns the brand of `field` in `owner`, which is a type, a method or an
/// error of the interface. The same table covers a method's parameters and
/// its reply.
pub(crate) fn brand(owner: &str, field: &str) -> Option<Brand> {
    match field {
        "id" => match owner {
            "EffectInfo" | "EffectSettings" => Some(Brand::EffectId),
            "ModelJob" | "GetJob" | "ListJobs" | "CancelJob" => Some(Brand::JobId),
            "ModelInfo" | "ModelRefreshInfo" | "ListModels" | "SetModel" | "DownloadModel"
            | "RemoveModel" => Some(Brand::ModelId),
            _ => None,
        },
        "job_id" if matches!(owner, "ModelJobOutcome" | "ModelInfo") => Some(Brand::JobId),
        "model" if matches!(owner, "ModelJob" | "ListJobs") => Some(Brand::ModelId),
        "active_model" if owner == "StatusSnapshot" => Some(Brand::ModelId),
        "name"
            if matches!(
                owner,
                "SourceDeviceInfo" | "SetSource" | "ImportVideo" | "RemoveVideo"
            ) =>
        {
            Some(Brand::SourceName)
        }
        "source_name" if owner == "StatusSnapshot" => Some(Brand::SourceName),
        _ => None,
    }
}
