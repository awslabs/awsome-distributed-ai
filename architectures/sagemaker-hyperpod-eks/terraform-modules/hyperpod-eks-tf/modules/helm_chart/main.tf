data "aws_region" "current" {}

locals {
  revision = var.rig_mode ? var.helm_repo_revision_rig : var.helm_repo_revision

  release_values = fileexists("/tmp/helm-repo/${var.helm_repo_path}/regional-values/values-${data.aws_region.current.region}.yaml") ? [
    file("/tmp/helm-repo/${var.helm_repo_path}/regional-values/values-${data.aws_region.current.region}.yaml")
  ] : []

  release_set = [
    {
      name  = "mlflow.enabled"
      value = var.enable_mlflow
    },
    {
      name  = "trainingOperators.enabled"
      value = var.enable_kubeflow_training_operators
    },
    {
      name  = "cluster-role-and-bindings.enabled"
      value = var.enable_cluster_role_and_bindings
    },
    {
      name  = "namespaced-role-and-bindings.enable"
      value = var.enable_namespaced_role_and_bindings
    },
    {
      name  = "team-role-and-bindings.enabled"
      value = var.enable_team_role_and_bindings
    },
    {
      name  = "gpu-operator.enabled"
      value = var.enable_gpu_operator
    },
    {
      name  = "nvidia-device-plugin.devicePlugin.enabled"
      value = var.enable_gpu_operator ? false : var.enable_nvidia_device_plugin
    },
    {
      name  = "neuron-device-plugin.devicePlugin.enabled"
      value = var.enable_neuron_device_plugin
    },
    {
      name  = "mpi-operator.enabled"
      value = var.enable_mpi_operator
    },
    {
      name  = "health-monitoring-agent.region",
      value = data.aws_region.current.region
    },
    {
      name  = "hyperpod-kubernetes-resource-monitor.region",
      value = data.aws_region.current.region
    },
    {
      name  = "deep-health-check.enabled"
      value = var.enable_deep_health_check
    },
    {
      name  = "job-auto-restart.enabled"
      value = var.enable_job_auto_restart
    },
    {
      name  = "hyperpod-patching.enabled"
      value = var.enable_hyperpod_patching
    },
    {
      name  = "cert-manager.enabled"
      value = "false"
    }
  ]

  # git_cleanup returns the clone to main and removes the fetched NVIDIA chart, so prepare the
  # clone before every install or upgrade of the release, not only when the revision changes.
  release_inputs = sha1(jsonencode([
    var.helm_release_name,
    var.namespace,
    local.revision,
    var.helm_repo_path,
    local.release_values,
    local.release_set
  ]))
}

resource "null_resource" "git_checkout" {
  triggers = {
    release = local.release_inputs
  }

  provisioner "local-exec" {
    working_dir = "/tmp/helm-repo"
    environment = {
      HELM_REPO_REVISION = local.revision
    }
    command = <<-EOT
      set -e
      case "$HELM_REPO_REVISION" in
        ""|-*) echo "Expected a Git revision, not an empty value or option" >&2; exit 1 ;;
      esac
      git reset --hard HEAD
      git clean -fd
      git checkout "$HELM_REPO_REVISION" --
    EOT
  }
}

# The gpu-operator subchart is a wrapper whose NVIDIA chart dependency is not vendored in the
# repo. dependency_update on the helm_release only resolves the top-level chart, so fetch the
# nested dependency first (mirrors the HyperPod CloudFormation Helm custom resource).
resource "null_resource" "gpu_operator_dependency_update" {
  count = var.enable_gpu_operator ? 1 : 0

  triggers = {
    release = local.release_inputs
  }

  provisioner "local-exec" {
    environment = {
      HELM_REPO_DIR      = "/tmp/helm-repo"
      HELM_REPO_PATH     = var.helm_repo_path
      HELM_REPO_REVISION = local.revision
    }
    command = <<-EOT
      set -e
      GPU_OPERATOR_PATH="$HELM_REPO_DIR/$HELM_REPO_PATH/charts/gpu-operator"
      if [ -d "$GPU_OPERATOR_PATH" ]; then
        helm dependency update "$GPU_OPERATOR_PATH"
      else
        echo "Warning: the chart at revision $HELM_REPO_REVISION has no GPU Operator ($GPU_OPERATOR_PATH not found)."
        echo "Warning: enable_gpu_operator = true has no effect at this revision, and the standalone NVIDIA device plugin stays disabled."
      fi
    EOT
  }

  depends_on = [
    null_resource.add_helm_repos,
    null_resource.git_checkout
  ]
}

resource "null_resource" "add_helm_repos" {
  provisioner "local-exec" {
    command = <<-EOT
      helm repo add nvidia https://nvidia.github.io/k8s-device-plugin
      helm repo add eks https://aws.github.io/eks-charts/
      helm repo update
    EOT
  }
}

resource "helm_release" "hyperpod" {
  name              = var.helm_release_name
  chart             = "/tmp/helm-repo/${var.helm_repo_path}"
  namespace         = var.namespace
  dependency_update = true
  wait              = false

  values = local.release_values
  set    = local.release_set

  depends_on = [
    null_resource.add_helm_repos,
    null_resource.git_checkout,
    null_resource.gpu_operator_dependency_update
  ]
}

resource "null_resource" "run_rig_script" {
  count = var.rig_mode ? 1 : 0

  provisioner "local-exec" {
    environment = {
      HELM_REPO_DIR    = "/tmp/helm-repo"
      REGION           = data.aws_region.current.region
      EKS_CLUSTER_NAME = var.eks_cluster_name
      RIG_SCRIPT_PATH  = var.rig_script_path
    }
    command = <<-EOT
      set -e
      entry="$HELM_REPO_DIR/$RIG_SCRIPT_PATH"
      script=$(realpath "$entry")
      # Check the configured entry and its target so symlinks stay within the checkout.
      git -C "$HELM_REPO_DIR" --literal-pathspecs ls-files --error-unmatch -- "$entry" "$script" > /dev/null
      test -f "$script"
      aws eks update-kubeconfig --region="$REGION" --name="$EKS_CLUSTER_NAME"
      cd "$(dirname "$entry")"
      chmod +x "$script"
      echo "y" | "./$(basename "$entry")"
    EOT
  }

  depends_on = [helm_release.hyperpod]
}

resource "null_resource" "git_cleanup" {
  provisioner "local-exec" {
    working_dir = "/tmp/helm-repo"
    command     = <<-EOT
      set -e
      git reset --hard HEAD
      git clean -fd
      git checkout main
    EOT
  }

  depends_on = [
    helm_release.hyperpod,
    null_resource.run_rig_script
  ]
}
