//! The two Windows programs of a stand-in box (advisor_pair_standin.py), from the product's own crates.
//!
//!   standin service FOLDER STOP LINK_PORT FRONT_PORT WORDS...   the service's body; ends when the file STOP is there
//!   standin hook                                               a session's hook, as Windows runs it: `ragon advise --hook`
use std::io::Read;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("hook") {
        let mut env = ragon_advise::Env::from_process();
        env.says_failures = env.set_up; // `cfg!(windows) && set_up` in Env::from_vars
        let mut input = String::new();
        std::io::stdin().read_to_string(&mut input).expect("the hook's input");
        if let Some(said) = ragon_advise::run_hook(ragon_advise::Event::PostToolUse, &input, &env, &|_, _| String::new()) {
            println!("{said}");
        }
        return;
    }
    let [_, folder, ends, link, front, words @ ..] = &args[..] else { panic!("usage: see the first lines") };
    let stop = Arc::new(AtomicBool::new(false));
    let (told, ends) = (stop.clone(), ends.clone());
    std::thread::spawn(move || {
        while !Path::new(&ends).exists() {
            std::thread::sleep(Duration::from_millis(50));
        }
        told.store(true, Ordering::SeqCst);
    });
    let ports = (link.parse().expect("a port"), front.parse().expect("a port"));
    let find = |_: &ragon_supervisor::advisor_stage::Stage| Some("127.0.0.1".to_string());
    std::process::exit(ragon_supervisor::advisor_stage::run(Path::new(folder), words, ports, &find, &stop));
}
