use clap::Parser;

fn main() -> anyhow::Result<()> {
    let cfg = fourier_drawing::cli::Config::parse();
    fourier_drawing::run(cfg)
}
