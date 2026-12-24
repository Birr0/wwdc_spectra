"""Run the reviewed Spender I sample preparation config explicitly."""

import hydra


@hydra.main(version_base=None, config_path="../../conf",
            config_name="experiment/spender_I_retrain/prepare")
def main(cfg):
    hydra.utils.instantiate(cfg.preparation)


if __name__ == "__main__":
    main()
