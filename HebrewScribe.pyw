from multiprocessing import freeze_support

if __name__ == "__main__":
    freeze_support()
    from hebrewscribe.ui.app import main

    main()
