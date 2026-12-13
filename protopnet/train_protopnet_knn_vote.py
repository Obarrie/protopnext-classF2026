"""
Train a Vanilla ProtoPNet, then score the test set with a profile kNN vote.

This command is separate from ``train-protopnet`` so the shared ProtoPNet
trainer stays unchanged. The learned prototypes stay in place. Each image
becomes a list of similarities to those prototypes, and the prediction is the
majority label of the nearest training lists. Fashion-MNIST uses the same
dataset flag as the other datasets: ``--dataset fashionmnist``.
"""

import logging

import click
import torch

from .cli import common_training_options
from .models.knn_protopnet import PrototypeProfileKNN
from .train_protopnet import train

log = logging.getLogger(__name__)


def _score_profile_knn(
    *,
    model,
    train_loader,
    test_loader,
    num_classes: int,
    k_neighbors: int,
    device: torch.device,
) -> None:
    """
    Score the trained prototypes with a profile vote.

    Each training image becomes a list of similarities to the learned
    prototypes. Each test image is classified by the majority label of the
    nearest lists. The prototype tensors are not replaced.
    """
    if k_neighbors < 1:
        log.info("Skipping profile kNN because k is %s.", k_neighbors)
        return
    if test_loader is None:
        log.info("Skipping profile kNN because this dataset has no test loader.")
        return

    knn = PrototypeProfileKNN(k_neighbors=k_neighbors)
    knn.fit(model, train_loader, num_classes=num_classes)
    metrics = knn.accuracy(model, test_loader, device=device)
    n_prototypes = int(model.prototype_layer.num_prototypes)
    log.info(
        "Profile kNN test accuracy %.4f (%d/%d), k=%d, prototypes=%d",
        metrics["accuracy"],
        metrics["n_correct"],
        metrics["n_examples"],
        k_neighbors,
        n_prototypes,
    )
    print(
        "Profile kNN test accuracy: "
        f"{metrics['accuracy']:.4f} "
        f"({metrics['n_correct']}/{metrics['n_examples']}), "
        f"k={k_neighbors}, prototypes={n_prototypes}"
    )


@click.command("train-protopnet-knn-vote")
@common_training_options
@click.option(
    "--num-prototypes-per-class",
    type=int,
    default=10,
)
@click.option(
    "--profile-knn-k",
    type=int,
    default=5,
    help=(
        "After training, score the test set by a majority vote of this many "
        "nearest training profiles. The learned prototypes stay in place. "
        "Use 0 to skip the vote. The default is 5."
    ),
)
def run(
    *,
    backbone="resnet50[pretraining=inaturalist]",
    pre_project_phase_len=5,
    phase_multiplier=1,
    latent_dim_multiplier_exp=None,
    joint_lr_step_size=5,
    post_project_phases=20,
    joint_epochs_per_phase=5,
    last_only_epochs_per_phase=10,
    cluster_coef=-0.8,
    separation_coef=0.08,
    l1_coef=0.0001,
    num_addon_layers=2,
    fa_func="serial",
    fa_coef=None,
    num_prototypes_per_class=10,
    lr_multiplier=1,
    lr_step_gamma=0.1,
    class_specific=True,
    dry_run=False,
    verify=False,
    dataset="CUB200",
    proto_channels=None,
    save_on_proto_updates=False,
    rsample_init=False,
    run_id=None,
    activation_function="l2",
    k_for_topk=1,
    profile_knn_k=5,
):
    """
    Train a Vanilla ProtoPNet, then score a profile kNN vote.

    Args:
    - profile_knn_k: int - nearest training profiles in the vote. Default 5. Pass 0 to train without scoring the vote.
    """
    model, split_dataloaders, device = train(
        backbone=backbone,
        pre_project_phase_len=pre_project_phase_len,
        phase_multiplier=phase_multiplier,
        latent_dim_multiplier_exp=latent_dim_multiplier_exp,
        joint_lr_step_size=joint_lr_step_size,
        post_project_phases=post_project_phases,
        joint_epochs_per_phase=joint_epochs_per_phase,
        last_only_epochs_per_phase=last_only_epochs_per_phase,
        cluster_coef=cluster_coef,
        separation_coef=separation_coef,
        l1_coef=l1_coef,
        num_addon_layers=num_addon_layers,
        fa_func=fa_func,
        fa_coef=fa_coef,
        num_prototypes_per_class=num_prototypes_per_class,
        lr_multiplier=lr_multiplier,
        lr_step_gamma=lr_step_gamma,
        class_specific=class_specific,
        dry_run=dry_run,
        verify=verify,
        dataset=dataset,
        proto_channels=proto_channels,
        save_on_proto_updates=save_on_proto_updates,
        rsample_init=rsample_init,
        run_id=run_id,
        activation_function=activation_function,
        k_for_topk=k_for_topk,
    )
    if dry_run:
        log.info("Skipping profile kNN because this is a dry run.")
        return
    _score_profile_knn(
        model=model,
        train_loader=split_dataloaders.project_loader,
        test_loader=split_dataloaders.test_loader,
        num_classes=split_dataloaders.num_classes,
        k_neighbors=profile_knn_k,
        device=device,
    )
